import os, sys, argparse

# Cap BLAS threads and enable persistent JAX compilation cache across runs
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/jax_cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

from functools import partial
import numpy as np
import jax, optax
import jax.numpy as jnp
from flax import nnx
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
from tqdm import tqdm
from xmipp_metadata.image_handler import ImageHandler
from hax.utils import *
from hax.utils.fsc import (
    hermitian_multiplicity, _shell_index,
    compute_fsc_weight, save_fourier_3dfsc, plot_3dfsc_and_cone_fill,
)
from hax.programs.gaussian_volume_fitting import GaussianSplatModel

OOB_WALL = 0.2              # Out-of-band Fourier damping weight beyond the resolution taper
SIGMA_HARD_MIN = 0.4        # Minimum physical Gaussian width (px) to prevent Nyquist aliasing
MIN_WEIGHT_FRAC = 0.005     # Pruning threshold relative to median positive Gaussian mass
LOSS_RATIOS = {"smooth": 1.0, "mc_swd": 0.08, "mc_eq": 0.08, "bound": 1.0, "sigma": 1.0}


def inv_softplus(x):
    """Numerically stable inverse softplus to initialize unconstrained positive sigma parameters."""
    x = jnp.asarray(x, dtype=jnp.float32)
    return jnp.where(x > 20.0, x, jnp.log(jnp.expm1(jnp.maximum(x, 1e-6))))


def peak_of_unit_gaussian(sigma_px):
    """Peak voxel value of a unit-mass 3D discrete Gaussian (1-term Poisson sum for grid aliasing)."""
    s = jnp.maximum(sigma_px, 0.25)
    return (jnp.sqrt(2.0 * jnp.pi) * s * (1.0 + 2.0 * jnp.exp(-2.0 * (jnp.pi ** 2) * (s ** 2)))) ** -3.0


def inside_mask(means_xyz, mask, grid_size):
    """Check whether normalized [-1, 1] Gaussian centers fall inside active mask voxels."""
    voxel_xyz = jnp.clip(jnp.round(means_xyz * 0.5 * grid_size + 0.5 * grid_size).astype(jnp.int32), 0, grid_size - 1)
    return mask[voxel_xyz[:, 2], voxel_xyz[:, 1], voxel_xyz[:, 0]] > 0


def prune_mask(means_xyz, positive_weights, mask, grid_size):
    """Keep Gaussians inside the mask with mass above MIN_WEIGHT_FRAC of the positive median."""
    pos_only = jnp.where(positive_weights > 0, positive_weights, jnp.nan)
    median_weight = jnp.nan_to_num(jnp.nanmedian(pos_only), nan=0.0)
    keep = (positive_weights > median_weight * MIN_WEIGHT_FRAC) & inside_mask(means_xyz, mask, grid_size)
    return keep if int(jnp.sum(keep)) > 0 else jnp.ones_like(keep, dtype=bool)


def sigma_summary(sigmas):
    arr = np.asarray(sigmas)
    return f"{np.percentile(arr, 5):.2f}/{np.median(arr):.2f}/{np.percentile(arr, 95):.2f}"


def estimate_init_gauss(volume, mask, max_gaussians, spacing_px, seed=42):
    """Density-proportional Gaussian initialization inside the mask."""
    coords_zyx = np.argwhere(mask > 0.0)
    n_active = len(coords_zyx)
    if n_active < 2:
        raise ValueError("Mask has fewer than 2 active voxels.")

    pos_density = np.clip(np.asarray(volume)[coords_zyx[:, 0], coords_zyx[:, 1], coords_zyx[:, 2]], 0.0, None).astype(np.float64)
    total_mass = float(np.sum(pos_density))
    n_pos = int(np.count_nonzero(pos_density > 0.0))

    # Estimate initial Gaussian count from active volume and sample centers proportional to positive density
    n_target = int(np.clip(int(n_active / spacing_px ** 3), 2, min(max_gaussians, n_active)))
    if total_mass < 1e-6 or n_pos < 2:
        sample_prob, n_init = np.full(n_active, 1.0 / n_active, dtype=np.float64), n_target
    else:
        sample_prob, n_init = pos_density / total_mass, min(n_target, n_pos)

    sampled_zyx = coords_zyx[np.random.default_rng(seed).choice(n_active, size=n_init, replace=False, p=sample_prob)]
    weights = np.full(n_init, total_mass / n_init, dtype=np.float32)

    # Convert (z, y, x) voxel indices to normalized [-1, 1] (x, y, z) and set initial sigma to mean NN distance
    half_grid = 0.5 * volume.shape[0]
    means_xyz = (sampled_zyx[:, [2, 1, 0]].astype(np.float32) - half_grid) / half_grid
    optimal_sigma_px = float(np.mean(cKDTree(means_xyz).query(means_xyz, k=2)[0][:, 1]) * half_grid)
    return {"means": means_xyz, "weights": weights}, optimal_sigma_px


def prepare_sharpening_operators(fsc_info, grid_size, sr, power_boost=2.0, output_gain=0.0,
                                 fit_gain=0.0, oob_wall=OOB_WALL):
    """Build FSC-optimal Wiener operators (purely 1D radial boost) + Fourier-derivative SWD & Wilson-band equalizer."""
    shell_idx, n_shells = _shell_index(grid_size)
    flat_shell = shell_idx.ravel()
    mult = hermitian_multiplicity(grid_size)
    shells = jnp.arange(n_shells)
    shell_sum = lambda arr: jax.ops.segment_sum(arr.ravel(), flat_shell, num_segments=n_shells + 1)[:n_shells]

    c2 = jnp.clip(jnp.asarray(fsc_info["wiener_c2"], jnp.float32), 0.0, 1.0)
    conf = jnp.sqrt(c2)
    env_raw = jnp.clip(jnp.asarray(fsc_info["envelope_3d"], jnp.float32), 0.0, 1.0).at[0, 0, 0].set(1.0)
    gate = jnp.asarray(fsc_info["gate"], jnp.float32)
    taper = jnp.asarray(fsc_info["taper_3d"], jnp.float32)
    taper_best_1d = jnp.asarray(fsc_info["taper_best_1d"], jnp.float32)
    best_s = int(fsc_info["best_s"])
    low_res_A = float(fsc_info["low_res_A"])
    best_res_A = float(fsc_info["best_res_A"])

    # Smooth L4 floor on the 3D envelope to cap maximum deconvolution gain without hard clipping
    alpha = max(float(power_boost), 0.0)
    out_cap = 1e6 if output_gain <= 0 else float(output_gain)
    env_out = ((env_raw ** 4 + out_cap ** -4.0) ** 0.25 if out_cap > 1.0 else jnp.ones_like(env_raw)).at[0, 0, 0].set(1.0)
    env_out = jnp.maximum(env_out, 1e-4)

    # Purely 1D radial boost removes Wiener damping while preserving intra-shell C^2/E ratios (optimal 0.5-FSC)
    gate_cnt = shell_sum(mult * gate)
    c2_meas_1d = jnp.where(gate_cnt >= 8.0, shell_sum(mult * gate * c2) / jnp.maximum(gate_cnt, 1e-12), 0.25)
    conf_meas_1d = jnp.sqrt(jnp.clip(c2_meas_1d, 0.0, 1.0))
    rad_boost_1d = (jnp.maximum(conf_meas_1d, 0.5) ** (-alpha)).at[0].set(1.0)
    rad_boost_3d = jnp.append(rad_boost_1d, 1.0)[shell_idx]

    base_gain = c2 * rad_boost_3d * taper
    gain_out = (base_gain / env_out).at[0, 0, 0].set(1.0)

    # Auto-calibrate split reference gain from the high-SNR band (conf >= 0.7) to keep target noise bounded
    if fit_gain is None or fit_gain <= 0:
        solid = np.asarray((conf >= 0.7) & (taper >= 0.5))
        g_np = np.asarray(gain_out)
        g_ref = float(np.percentile(g_np[solid], 95.0)) if np.any(solid) else 1.0
    else:
        g_ref = float(fit_gain)
    g_ref = max(g_ref, 1.0)

    # Split deconvolution across forward and target operators (same stationary point R* = gain_out * T) + OOB wall
    split_s = (1.0 / jnp.sqrt(1.0 + (gain_out / g_ref) ** 2)).at[0, 0, 0].set(1.0)
    inband = conf * gate * taper
    forward_w = (inband * split_s + float(oob_wall) * (1.0 - taper)).at[0, 0, 0].set(1.0)
    target_w = (inband * gain_out * split_s).at[0, 0, 0].set(1.0)

    cap_label = "no cap" if output_gain <= 0 else f"{output_gain:.0f}x"
    print(f"  3D Wiener (FSC-optimal radial boost): Guinier [{low_res_A:.1f}-{best_res_A:.1f} A] "
          f"B_iso {fsc_info['b_iso']:.1f} A^2 | C^2/(c_s^{alpha:.1f}*E) "
          f"(fit ref {g_ref:.1f}x, out cap: {cap_label}, max target {float(jnp.max(target_w)):.1f}x, "
          f"max out {float(jnp.max(gain_out)):.1f}x)")

    # Extract principal missing axis (u_miss) and anisotropy-weighted orthogonal reference axes (e1, e2)
    aniso = fsc_info["anisotropy"]
    if aniso["active"]:
        eigvals, eigvecs = np.linalg.eigh(aniso["cov_norm"].astype(np.float64))
        e1 = eigvecs[:, 0] / max(float(np.linalg.norm(eigvecs[:, 0])), 1e-12)
        e2 = eigvecs[:, 1] / max(float(np.linalg.norm(eigvecs[:, 1])), 1e-12)
        u_miss = eigvecs[:, 2] / max(float(np.linalg.norm(eigvecs[:, 2])), 1e-12)

        w1_raw = max(float(eigvals[2] - eigvals[0]), 1e-6)
        w2_raw = max(float(eigvals[2] - eigvals[1]), 1e-6)
        w_e1, w_e2 = w1_raw / (w1_raw + w2_raw), w2_raw / (w1_raw + w2_raw)

        # Restrict SWD bandpass strictly to shells where missing directions account for at least 5%
        low_s = max(3, int(round((grid_size * sr) / low_res_A)))
        r_band = jnp.append(taper_best_1d, 0.0)[shell_idx]

        miss_frac_shell = shell_sum(mult * (1.0 - gate)) / jnp.maximum(shell_sum(mult), 1.0)
        in_search = (shells >= low_s) & (shells <= best_s) & (miss_frac_shell >= 0.05)
        null_lo_s = int(jnp.min(jnp.where(in_search, shells, best_s))) if bool(jnp.any(in_search)) else low_s
        null_lo_s = min(null_lo_s, max(best_s - 2, 3))
        null_lo_A = float((grid_size * sr) / max(null_lo_s, 1))

        t_hp = jnp.clip((shells.astype(jnp.float32) - (null_lo_s - 1.5)) / 3.0, 0.0, 1.0)
        band_null_3d = jnp.append(0.5 * (1.0 - jnp.cos(jnp.pi * t_hp)) * taper_best_1d, 0.0)[shell_idx]

        # Build per-shell measured vs. missing weights for statistically valid shells (>= 16 modes each)
        measured_w = mult * gate * r_band
        missing_w = mult * (1.0 - gate) * r_band
        measured_count = shell_sum(measured_w)
        missing_count = shell_sum(missing_w)
        valid_shells = ((shells >= low_s) & (shells <= best_s) & (measured_count >= 16.0) & (missing_count >= 16.0)).astype(jnp.float32)
        n_valid = int(jnp.sum(valid_shells))

        # Wilson isotropy ramp: equalize under-fill only below 4.5 A and widen upper cap in 4.5-10 A secondary structure
        res_s = (grid_size * sr) / jnp.maximum(shells.astype(jnp.float32), 1.0)
        wilson_1d = 0.5 * (1.0 - jnp.cos(jnp.pi * jnp.clip((5.5 - res_s) / 1.0, 0.0, 1.0)))
        tol_hi_1d = 0.10 * wilson_1d + 0.35 * (1.0 - wilson_1d)
        eq_under_w = valid_shells * missing_count * wilson_1d
        eq_over_w = valid_shells * missing_count
        n_wilson = int(jnp.sum((valid_shells > 0.0) & (wilson_1d > 0.05)))

        mc_tensors = {
            "gate": gate,
            "band_null": band_null_3d,
            "shell_idx": shell_idx,
            "u_miss": jnp.asarray(u_miss, dtype=jnp.float32),
            "e1": jnp.asarray(e1, dtype=jnp.float32),
            "e2": jnp.asarray(e2, dtype=jnp.float32),
            "w_e1": jnp.float32(w_e1),
            "w_e2": jnp.float32(w_e2),
            "flat_shell": flat_shell,
            "measured_w": measured_w.ravel(),
            "missing_w": missing_w.ravel(),
            "measured_count": jnp.maximum(measured_count, 1.0),
            "missing_count": jnp.maximum(missing_count, 1.0),
            "valid_shells": valid_shells,
            "tol_hi_1d": tol_hi_1d,
            "eq_under_w": eq_under_w,
            "eq_under_w_sum": jnp.maximum(jnp.sum(eq_under_w), 1.0),
            "eq_over_w": eq_over_w,
            "eq_over_w_sum": jnp.maximum(jnp.sum(eq_over_w), 1.0),
        }
        mc_info = {
            "hinge_lo_A": low_res_A,
            "null_lo_A": null_lo_A,
            "n_shells": int(n_shells),
            "n_cap_shells": n_valid,
            "n_wilson_shells": n_wilson,
            "missing_fraction": aniso["missing_fraction"],
            "missing_axis_zyx": aniso["missing_axis_zyx"],
        }
    else:
        mc_tensors, mc_info = None, None

    return {
        "forward_weight": forward_w,
        "target_weight": target_w,
        "gain_out": gain_out,
        "gate": fsc_info["gate"],
        "taper_3d": taper,
        "wiener_c2": fsc_info["wiener_c2"],
        "res_A": fsc_info["res_A"],
        "best_res_A": best_res_A,
        "anisotropy": aniso,
        "mc_tensors": mc_tensors,
        "mc_info": mc_info,
    }


@jax.jit
def half_map_gradient(graphdef, state, half_data, data, smooth_weight):
    """Data-only gradient (L2 + smoothed residual) against a single half-map."""
    model, _ = nnx.merge(graphdef, state)

    def half_loss_fn(m):
        recon_ft = m(no_ringing=True, return_ft=True)
        recon_blur = jnp.fft.irfftn(recon_ft * data["forward_weight"], s=half_data.shape) * data["mask"]
        residual = recon_blur - half_data
        residual_ft = jnp.fft.rfftn(residual)
        l2 = jnp.sum(residual ** 2) / data["active_voxels"]
        smooth_pwr = residual_ft.real ** 2 + residual_ft.imag ** 2
        smooth = smooth_weight * jnp.sum(data["smooth_grad_weight"] * smooth_pwr) / data["active_voxels"]
        return l2 + smooth

    return nnx.grad(half_loss_fn)(model)


@partial(jax.jit, static_argnames=("mode", "use_missing_cone", "n_shells"))
def sharpening_step_volume(graphdef, state, data, loss_weights, sigma_bounds, sigma_grad_scales,
                           fill_weight, mode="step", use_missing_cone=False, n_shells=1):
    """mode='step' updates parameters; mode='aux' returns raw loss terms for recalibration."""
    model, optimizer = nnx.merge(graphdef, state)
    mask = data["mask"]
    active_voxels = data["active_voxels"]
    grid_size = mask.shape[0]

    def loss_fn(m):
        recon_ft = m(no_ringing=True, return_ft=True)
        recon_blur = jnp.fft.irfftn(recon_ft * data["forward_weight"], s=mask.shape) * mask
        residual = recon_blur - data["target_mean"]

        # Blend RMS-scaled half-map cross-L1 (noise-robust) with consensus L2 fidelity
        l1_h1 = jnp.sum(jnp.abs(recon_blur - data["half1_data"]))
        l1_h2 = jnp.sum(jnp.abs(recon_blur - data["half2_data"]))
        l1_cross = 0.5 * (l1_h1 + l1_h2) / active_voxels
        l2_data = jnp.sum(residual ** 2) / active_voxels
        recon_loss = data["l1_weight"] * (data["data_rms"] * l1_cross) + (1.0 - data["l1_weight"]) * l2_data

        # Parseval-equivalent smoothed-gradient residual emphasizing feature edges at detail scale
        residual_ft = jnp.fft.rfftn(residual)
        raw_smooth = jnp.sum(data["smooth_grad_weight"] * (residual_ft.real ** 2 + residual_ft.imag ** 2)) / active_voxels

        if use_missing_cone:
            mc = data["missing_cone"]
            # Detach measured Fourier modes so missing-cone priors only steer the null space (1 - gate)
            ft_null = jax.lax.stop_gradient(recon_ft * mc["gate"]) + recon_ft * (1.0 - mc["gate"])

            # Compute per-shell reference power in measured vs. missing directions
            pwr = (ft_null.real ** 2 + ft_null.imag ** 2).ravel()
            p_meas = jax.lax.stop_gradient(
                jax.ops.segment_sum(mc["measured_w"] * pwr, mc["flat_shell"], num_segments=n_shells + 1)[:n_shells]
                / mc["measured_count"]
            )
            p_miss = (
                jax.ops.segment_sum(mc["missing_w"] * pwr, mc["flat_shell"], num_segments=n_shells + 1)[:n_shells]
                / mc["missing_count"]
            )

            # Phase-preserving amplitude equalizer (Wilson band) + dead-zone over-fill ceiling
            r_amp = jnp.sqrt((p_miss + 1e-6 * p_meas + 1e-12) / (p_meas + 1e-12))
            mc_under = jnp.sum(mc["eq_under_w"] * (nnx.relu(1.0 - r_amp) ** 2)) / mc["eq_under_w_sum"]
            mc_cap = jnp.sum(mc["eq_over_w"] * (nnx.relu(r_amp - (1.0 + mc["tol_hi_1d"])) ** 2)) / mc["eq_over_w_sum"]
            raw_mc_eq = fill_weight * mc_under + 2.0 * mc_cap
            mc_eq_cal = mc_under + 2.0 * mc_cap  # Unramped value for stable weight calibration

            # Volume-weighted mean missing-to-measured power fill ratio for logging
            valid_s = (mc["valid_shells"] > 0.0) & (p_meas > 1e-12)
            mc_fill = (
                jnp.sum(jnp.where(valid_s, (p_miss / jnp.maximum(p_meas, 1e-12)) * mc["missing_count"], 0.0))
                / jnp.maximum(jnp.sum(jnp.where(valid_s, mc["missing_count"], 0.0)), 1.0)
            )

            # Whiten null-space spectrum by shell so all resolutions weigh equally in Riesz-SWD
            whiten_1d = jax.lax.stop_gradient((1.0 / jnp.sqrt(p_meas + 1e-4 * jnp.max(p_meas) + 1e-12)).at[0].set(0.0))
            ft_w = ft_null * mc["band_null"] * jnp.append(whiten_1d, 0.0)[mc["shell_idx"]]

            # Exact Fourier-space directional derivatives (3D Riesz transform) with zero grid-axis bias
            iz, iy, ix = mc["mask_zyx"][:, 0], mc["mask_zyx"][:, 1], mc["mask_zyx"][:, 2]
            fz = jnp.fft.fftfreq(grid_size)[:, None, None]
            fy = jnp.fft.fftfreq(grid_size)[None, :, None]
            fx = jnp.fft.rfftfreq(grid_size)[None, None, :]
            kr = jnp.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
            inv_kr = jnp.where(kr > 0.0, 1.0 / jnp.maximum(kr, 1e-12), 0.0)

            def sorted_fourier_dir(u):
                uk = (u[0] * fz + u[1] * fy + u[2] * fx) * inv_kr
                d = jnp.fft.irfftn(jax.lax.complex(-uk * ft_w.imag, uk * ft_w.real), s=mask.shape)[iz, iy, ix]
                return jnp.sort(jnp.sqrt(d ** 2 + 1e-12))

            # Match missing-axis directional edge distribution to the well-measured reference via 1D SWD
            q_miss = sorted_fourier_dir(mc["u_miss"])
            q_ref = jax.lax.stop_gradient(
                mc["w_e1"] * sorted_fourier_dir(mc["e1"]) + mc["w_e2"] * sorted_fourier_dir(mc["e2"])
            )
            raw_mc_swd = jnp.mean((q_miss - q_ref) ** 2) / (jnp.mean(q_ref ** 2) + 1e-12)
        else:
            raw_mc_swd = raw_mc_eq = mc_eq_cal = mc_under = mc_cap = mc_fill = jnp.float32(0.0)

        # Soft quadratic barriers confining Gaussian centers to the mask box and widths to physical bounds
        raw_bound = jnp.mean(nnx.relu(jnp.abs(m.means.get_value()) - data["bound_limit"][None, :]) ** 2)
        sigmas = m.get_sigmas(clip=False)
        raw_sigma = jnp.mean(nnx.relu(sigmas - sigma_bounds[1]) ** 2 + nnx.relu(sigma_bounds[0] - sigmas) ** 2)

        total_loss = (
            recon_loss
            + loss_weights["smooth"] * raw_smooth
            + loss_weights["mc_swd"] * raw_mc_swd
            + loss_weights["mc_eq"] * raw_mc_eq
            + loss_weights["bound"] * raw_bound
            + loss_weights["sigma"] * raw_sigma
        )
        aux = {
            "recon": recon_loss, "l2_data": l2_data,
            "smooth": raw_smooth,
            "mc_swd": raw_mc_swd, "mc_eq": raw_mc_eq, "mc_eq_cal": mc_eq_cal,
            "mc_under": mc_under, "mc_cap": mc_cap, "mc_fill": mc_fill,
            "bound": raw_bound, "sigma": raw_sigma,
        }
        return total_loss, aux

    if mode == "aux":
        return loss_fn(model)[1]

    (loss_val, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    g_sig_scale, l_sig_scale = sigma_grad_scales

    # Gate global/local sigma gradients and zero-mean delta_sigma updates to decouple local vs. global scale
    grads.sigma_param.set_value(grads.sigma_param.get_value() * g_sig_scale)
    if "delta_sigma" in grads:
        g_loc = grads.delta_sigma.get_value()
        grads.delta_sigma.set_value((g_loc - jnp.mean(g_loc)) * l_sig_scale)

    optimizer.update(model, grads)
    return loss_val, aux, grads, nnx.state((model, optimizer))


def adapt_merge_gaussians(model, grads, h1_grads, h2_grads, key, target_peak, mask,
                          max_gaussians, merge_spacing_px, lr, polish_steps, min_sigma):
    """Prune, moment-conserving merge, and half-map-coherent split of Gaussians with fresh Adam schedule."""
    grid_size = model.grid_size
    has_local = model.delta_sigma is not None
    levels = model.sigma_levels
    sigma_lo = max(float(min_sigma), levels[0]) if has_local else float(min_sigma)
    sigma_hi = levels[-1] if has_local else None

    means = model.means.get_value()
    positive_weights = nnx.relu(model.weights.get_value())
    sigma_global = jax.nn.softplus(model.sigma_param.get_value())[0]

    keep = prune_mask(means, positive_weights, mask, grid_size)
    means, positive_weights = means[keep], positive_weights[keep]
    grad_means = grads.means.get_value()[keep]
    grad_h1 = h1_grads.means.get_value()[keep]
    grad_h2 = h2_grads.means.get_value()[keep]
    sigmas = model.get_sigmas(clip=True)[keep] if has_local else None

    cell_px = float(0.5 * merge_spacing_px)
    kernel_peak = peak_of_unit_gaussian(jnp.maximum(sigmas if has_local else sigma_global, cell_px))

    # Hash Gaussian centers into cubic cells of width 0.5 * merge_spacing_px for O(K) neighbor grouping
    cell_coords = np.rint(np.asarray(means, dtype=np.float64) / (cell_px * (2.0 / grid_size))).astype(np.int64)
    cell_coords -= cell_coords.min(axis=0)
    nx, ny, nz = cell_coords.max(axis=0) + 1
    cell_ids = cell_coords[:, 0] + cell_coords[:, 1] * nx + cell_coords[:, 2] * (nx * ny)
    solo_ids = (nx * ny * nz) + np.arange(len(cell_coords), dtype=np.int64)

    # Merge low-gradient Gaussians per cell unless combined peak density would exceed 1.5x target_peak
    grad_norm_pre = np.asarray(jnp.linalg.norm(grad_means, axis=-1))
    group_ids = np.where(grad_norm_pre < np.mean(grad_norm_pre), cell_ids, solo_ids)
    _, cell_of_gaussian = np.unique(group_ids, return_inverse=True)
    cell_mass = np.bincount(cell_of_gaussian, weights=np.asarray(positive_weights, dtype=np.float64))
    would_explode = (cell_mass[cell_of_gaussian] * np.asarray(kernel_peak)) > (float(target_peak) * 1.5)
    group_ids = np.where(would_explode, solo_ids, group_ids)

    unique_groups, group_inv_np = np.unique(group_ids, return_inverse=True)
    n_groups = int(len(unique_groups))
    group_inv = jnp.asarray(group_inv_np, dtype=jnp.int32)
    gsum = lambda arr: jax.ops.segment_sum(arr, group_inv, num_segments=n_groups)
    group_counts = jnp.maximum(gsum(jnp.ones_like(positive_weights)), 1.0)

    # Conserve total mass, center of mass, and isotropic second moment (parallel-axis theorem) on merge
    merged_weights = gsum(positive_weights)
    safe_weights = jnp.where(merged_weights > 0, merged_weights, 1.0)
    merged_means = gsum(means * positive_weights[:, None]) / safe_weights[:, None]

    if has_local:
        offset_px = (means - merged_means[group_inv]) * (0.5 * grid_size)
        merged_var = gsum(positive_weights * (sigmas ** 2 + jnp.sum(offset_px ** 2, axis=-1) / 3.0)) / safe_weights
        fallback_var = jax.ops.segment_max(sigmas ** 2, group_inv, num_segments=n_groups)
        merged_sigmas = jnp.clip(jnp.sqrt(jnp.where(merged_weights > 0, merged_var, fallback_var)), sigma_lo, sigma_hi)
        kernel_peak = peak_of_unit_gaussian(jnp.maximum(merged_sigmas, cell_px))
    else:
        merged_sigmas = None

    # Split top-15% gradient Gaussians only when both half-maps agree on direction, plus any over-dense spikes
    merged_grads = gsum(grad_means) / group_counts[:, None]
    merged_grad_norm = jnp.linalg.norm(merged_grads, axis=-1)
    h1_dir = gsum(grad_h1) / group_counts[:, None]
    h2_dir = gsum(grad_h2) / group_counts[:, None]
    is_coherent = jnp.sum(h1_dir * h2_dir, axis=-1) > 0

    peak_density = merged_weights * kernel_peak
    is_exploding = peak_density > (target_peak * 1.5)
    is_signal = peak_density > (target_peak * 0.01)
    is_high_grad = merged_grad_norm >= jnp.percentile(merged_grad_norm, 85.0)
    split_mask = (is_high_grad & is_signal & is_coherent) | is_exploding

    budget = max(int(max_gaussians) - n_groups, 0)
    if budget == 0:
        split_mask = jnp.zeros_like(split_mask, dtype=bool)
    elif int(jnp.sum(split_mask)) > budget:
        top_idx = jnp.argsort(-jnp.where(split_mask, merged_grad_norm, -jnp.inf))[:budget]
        split_mask = jnp.zeros_like(split_mask).at[top_idx].set(True) & split_mask

    keep_unsplit = ~split_mask
    new_means = [merged_means[keep_unsplit]]
    new_weights = [merged_weights[keep_unsplit]]
    new_sigmas = [merged_sigmas[keep_unsplit]] if has_local else None

    # Displace split child pairs along gradient (+15% jitter) while conserving total mass and variance
    n_split = int(jnp.sum(split_mask))
    if n_split > 0:
        split_means = merged_means[split_mask]
        split_weights = merged_weights[split_mask] * 0.5
        split_grads = merged_grads[split_mask]
        split_grad_norm = jnp.linalg.norm(split_grads, axis=-1, keepdims=True)

        rand_dir = jax.random.normal(key, split_means.shape)
        rand_dir = rand_dir / (jnp.linalg.norm(rand_dir, axis=-1, keepdims=True) + 1e-8)
        unit_grad = split_grads / (split_grad_norm + 1e-8)
        split_dir = jnp.where(split_grad_norm > 1e-8, unit_grad + 0.15 * rand_dir, rand_dir)
        split_dir = split_dir / (jnp.linalg.norm(split_dir, axis=-1, keepdims=True) + 1e-8)

        split_sigma = merged_sigmas[split_mask, None] if has_local else sigma_global
        offset = split_dir * (0.35 * split_sigma / (0.5 * grid_size))
        new_means.extend([split_means - offset, split_means + offset])
        new_weights.extend([split_weights, split_weights])
        if has_local:
            offset_px_sq = jnp.sum((offset * (0.5 * grid_size)) ** 2, axis=-1)
            child_sigmas = jnp.sqrt(jnp.maximum(merged_sigmas[split_mask] ** 2 - offset_px_sq / 3.0, sigma_lo ** 2))
            new_sigmas.extend([child_sigmas, child_sigmas])

    model.means = nnx.Param(jnp.concatenate(new_means, axis=0))
    model.weights = nnx.Param(jnp.concatenate(new_weights, axis=0))

    sig_msg = ""
    if has_local:
        final_sigmas = jnp.concatenate(new_sigmas, axis=0)
        median_sigma = jnp.clip(jnp.median(final_sigmas), sigma_lo, sigma_hi)
        model.sigma_param = nnx.Param(jnp.array([inv_softplus(median_sigma)], dtype=jnp.float32))
        model.delta_sigma = nnx.Param((final_sigmas - median_sigma).astype(jnp.float32))
        sig_msg = f"| global {float(median_sigma):.2f} / local {sigma_summary(final_sigmas)} px (p5/med/p95)"

    print(f"\n[Densify] K {len(keep)} -> {len(model.means.get_value())} "
          f"| pruned {int(jnp.sum(~keep))} merged {len(means) - n_groups} "
          f"split {n_split} (exploding {int(jnp.sum(is_exploding))}) {sig_msg}", flush=True)

    # Warmup prevents Adam cold-start spikes after topology changes; cosine decay polishes the final stage
    schedule = (
        optax.warmup_cosine_decay_schedule(0.0, lr, 50, polish_steps, lr * 0.05)
        if polish_steps > 50 else optax.linear_schedule(0.0, lr, transition_steps=50)
    )
    return nnx.Optimizer(model, optax.adam(schedule), wrt=nnx.Param)


def sharp_volume(consensus_vol, half1_vol, half2_vol, deconv, mask=None, l1_weight=0.2,
                 n_iterations=500, max_iterations=5000, learning_rate=0.01, max_gaussians=50000,
                 init_spacing_px=2.0, detail_spacing_px=2.0, local_sigma=True, sigma_level_ratio=1.45,
                 sigma_hard_min=SIGMA_HARD_MIN, log_every=50):
    """Fit an adaptive 3D Gaussian mixture to deconvolved half-maps with missing-cone recovery."""
    grid_size = consensus_vol.shape[0]
    inside = np.asarray(mask) > 0 if mask is not None else np.ones(consensus_vol.shape, bool)
    active_mask = jnp.asarray(mask, dtype=jnp.float32) if mask is not None else jnp.ones(consensus_vol.shape, dtype=jnp.float32)

    # Normalize map amplitudes by p99 inside the mask for scale-invariant optimization
    intensity_scale = float(np.percentile(np.asarray(consensus_vol)[inside], 99))
    if not intensity_scale > 0:
        intensity_scale = float(np.max(np.abs(np.asarray(consensus_vol)))) or 1.0

    consensus_vol = consensus_vol / intensity_scale
    half1_vol = half1_vol / intensity_scale
    half2_vol = half2_vol / intensity_scale

    # Define warmup/free width bounds and geometric scale pyramid for local-sigma splatting
    sigma_soft_min = max(detail_spacing_px / 3.0, sigma_hard_min)
    sigma_max = max(2.5, 1.5 * init_spacing_px)
    sigma_bounds_warmup = jnp.array([sigma_soft_min, sigma_max], dtype=jnp.float32)
    sigma_bounds_free = jnp.array([sigma_hard_min, sigma_max], dtype=jnp.float32)
    if local_sigma:
        top_sigma = 1.25 * sigma_max
        n_lvls = max(int(np.ceil(np.log(top_sigma / sigma_hard_min) / np.log(sigma_level_ratio))) + 1, 2)
        levels = tuple(float(sigma_hard_min * (top_sigma / sigma_hard_min) ** (k / (n_lvls - 1))) for k in range(n_lvls))
    else:
        levels = None
    print(f"{bcolors.OKBLUE}Sigma bounds: hard {sigma_hard_min:.2f} / warmup {sigma_soft_min:.2f} - {sigma_max:.2f} px{bcolors.ENDC}")

    def apply_filter(vol, weight):
        return jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(vol, jnp.float32)) * weight, s=vol.shape) * active_mask

    # Reference peak density (spike ceiling in densify) and filtered half-map targets + RMS scale
    deconv_ref = np.asarray(apply_filter(consensus_vol, deconv["gain_out"] * deconv["gate"]))
    peak_p999 = float(np.percentile(deconv_ref[inside], 99.9))
    target_peak = jnp.float32(peak_p999 if peak_p999 > 0 else max(float(np.max(deconv_ref)), 1e-6))

    half1_data = apply_filter(half1_vol, deconv["target_weight"])
    half2_data = apply_filter(half2_vol, deconv["target_weight"])
    target_mean = 0.5 * (half1_data + half2_data)
    active_voxels = jnp.maximum(jnp.float32(1.0), jnp.sum(active_mask))
    data_rms = jnp.sqrt(jnp.sum(target_mean ** 2) / active_voxels + 1e-12)

    # Initialize Gaussians proportional to positive density and compute tight normalized mask bounding box
    rngs = nnx.Rngs(42)
    if mask is not None:
        manual_init, opt_sigma = estimate_init_gauss(consensus_vol, mask, max_gaussians, init_spacing_px, seed=42)
        model = GaussianSplatModel(
            manual_init=manual_init, sigma=float(inv_softplus(max(opt_sigma, sigma_soft_min))),
            grid_size=grid_size, sigma_levels=levels, rngs=rngs,
        )
        coords_zyx = np.argwhere(inside)
        half_grid = 0.5 * grid_size
        max_extent = np.max(np.abs((coords_zyx[:, [2, 1, 0]] - half_grid) / half_grid), axis=0)
        bound_limit = jnp.asarray(np.minimum(max_extent + 2.0 / half_grid, 0.98), dtype=jnp.float32)
    else:
        bound_limit = jnp.full((3,), 0.95, dtype=jnp.float32)
        model = GaussianSplatModel(
            n_init=1000, sigma=float(inv_softplus(max(1.0, sigma_soft_min))),
            grid_size=grid_size, sigma_levels=levels, rngs=rngs,
        )

    optimizer = nnx.Optimizer(model, optax.adam(learning_rate), wrt=nnx.Param)
    sigma_anchor = model.get_sigmas(clip=True) if local_sigma else None
    if local_sigma:
        init_sig = float(jax.nn.softplus(model.sigma_param.get_value())[0])
        print(f"{bcolors.OKBLUE}Local sigma: {len(levels)} levels {levels[0]:.2f} - {levels[-1]:.2f} px "
              f"(ratio {levels[1] / levels[0]:.2f}), init {init_sig:.2f} px{bcolors.ENDC}")

    # Fourier-space Gaussian-smoothed gradient kernel peaking at wavelength 2 * detail_spacing_px
    smooth_sigma_px = detail_spacing_px / np.pi
    freq_sq = (
        np.fft.fftfreq(grid_size)[:, None, None] ** 2
        + np.fft.fftfreq(grid_size)[None, :, None] ** 2
        + np.fft.rfftfreq(grid_size)[None, None, :] ** 2
    )
    bandpass = (4.0 * np.pi ** 2) * freq_sq * np.exp(-4.0 * np.pi ** 2 * (smooth_sigma_px ** 2) * freq_sq)
    smooth_grad_weight = jnp.asarray(
        hermitian_multiplicity(grid_size) * (bandpass / float(grid_size) ** 3),
        dtype=jnp.float32,
    )
    print(f"{bcolors.OKBLUE}Residual metric: smoothed gradient, s {smooth_sigma_px:.2f} px "
          f"(peak at {2.0 * np.pi * smooth_sigma_px:.2f} px){bcolors.ENDC}")

    # Subsample active mask voxels (<= 32k) to bound sorting cost in Riesz-SWD
    mc_tensors_raw, mc_info = deconv["mc_tensors"], deconv["mc_info"]
    mc_active = mc_tensors_raw is not None
    n_shells = mc_info["n_shells"] if mc_active else 1
    if mc_active:
        mask_coords = np.argwhere(inside).astype(np.int32)
        if len(mask_coords) > 32768:
            sel = np.random.default_rng(42).choice(len(mask_coords), size=32768, replace=False)
            mask_coords = mask_coords[sel]
        mc_tensors = {**mc_tensors_raw, "mask_zyx": jnp.asarray(mask_coords, dtype=jnp.int32)}
        print(
            f"{bcolors.OKBLUE}Missing-cone recovery (Riesz-SWD + Wilson-band Equalizer): "
            f"axis (z,y,x)={np.round(mc_info['missing_axis_zyx'], 2)} | miss {mc_info['missing_fraction']:.1%} "
            f"| SWD [{mc_info['null_lo_A']:.1f}-{deconv['best_res_A']:.1f} A] "
            f"| eq {mc_info['n_wilson_shells']}/{mc_info['n_cap_shells']} Wilson shells (d < 5.5 A){bcolors.ENDC}"
        )
    else:
        mc_tensors = None

    data = {
        "half1_data": half1_data, "half2_data": half2_data, "target_mean": target_mean,
        "mask": active_mask, "active_voxels": active_voxels, "data_rms": data_rms,
        "forward_weight": deconv["forward_weight"], "smooth_grad_weight": smooth_grad_weight,
        "missing_cone": mc_tensors, "l1_weight": jnp.float32(l1_weight), "bound_limit": bound_limit,
    }

    zero_f32, one_f32 = jnp.float32(0.0), jnp.float32(1.0)
    loss_weights = {k: (zero_f32 if k.startswith("mc_") else one_f32) for k in LOSS_RATIOS}

    # Rescale auxiliary weights independently so each term holds its target ratio relative to data loss
    def recalibrate_weights(aux, use_mc):
        recon = max(float(aux["recon"]), 1e-12)
        l2 = max(float(aux["l2_data"]), 1e-12)
        return {
            "smooth": jnp.float32(l2 * LOSS_RATIOS["smooth"] / max(float(aux["smooth"]), 1e-4 * l2, 1e-12)),
            "mc_swd": jnp.float32(recon * LOSS_RATIOS["mc_swd"] / max(float(aux["mc_swd"]), 0.005)) if use_mc else zero_f32,
            "mc_eq": jnp.float32(recon * LOSS_RATIOS["mc_eq"] / max(float(aux["mc_eq_cal"]), 0.05)) if use_mc else zero_f32,
            "bound": jnp.float32(recon * LOSS_RATIOS["bound"] / max(float(aux["bound"]), 0.05)),
            "sigma": jnp.float32(recon * LOSS_RATIOS["sigma"] / max(float(aux["sigma"]), 0.05)),
        }

    # Stage milestones: global-sigma warmup, delayed MC onset, and topology/sigma freeze for final polish
    freeze_steps = min(n_iterations, max_iterations // 3)
    mc_start = freeze_steps // 2
    densify_stop = int(0.75 * max_iterations)

    print(f"\n{bcolors.OKCYAN}###### Starting Adaptive Fit on {grid_size}^3 volume... ######{bcolors.ENDC}")
    graphdef, state = nnx.split((model, optimizer))
    current_k, key = len(model.means.get_value()), jax.random.PRNGKey(42)

    with tqdm(range(max_iterations), desc="Fitting volume", file=sys.stdout, ascii=" >=", colour="green",
              bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}") as pbar:
        for i in range(max_iterations):
            is_densify = (i > 0 and i % n_iterations == 0 and i <= densify_stop)
            sigma_bounds = sigma_bounds_warmup if i < freeze_steps else sigma_bounds_free
            use_missing_cone = mc_active and (i >= mc_start)
            # Ramp in Wilson-band amplitude equalization only after SWD has established missing-cone structure
            fill_weight = (
                jnp.float32(np.clip((i - freeze_steps) / max(n_iterations, 1), 0.0, 1.0))
                if use_missing_cone else zero_f32
            )

            sigma_grad_scales = (
                zero_f32 if (local_sigma and i > densify_stop) else one_f32,
                zero_f32 if (local_sigma and (i < freeze_steps or i > densify_stop)) else one_f32,
            )

            # Sync local-sigma anchor when unfreezing local sigmas outside a densify step
            if local_sigma and i == freeze_steps and not is_densify:
                sigma_anchor = nnx.merge(graphdef, state)[0].get_sigmas(clip=True)

            if is_densify:
                key, subkey = jax.random.split(key)
                h1_grads = half_map_gradient(graphdef, state, half1_data, data, loss_weights["smooth"])
                h2_grads = half_map_gradient(graphdef, state, half2_data, data, loss_weights["smooth"])
                model, optimizer = nnx.merge(graphdef, state)

                # Half-map evidence test at midpoint sigma: revert local narrowing unless both halves support it
                if local_sigma:
                    sigma_base = jax.nn.softplus(model.sigma_param.get_value())[0]
                    cur_sig = jnp.clip(model.get_sigmas(clip=False), levels[0], levels[-1])
                    if i > freeze_steps:
                        narrowed = cur_sig < (sigma_anchor - 1e-4)
                        if bool(jnp.any(narrowed)):
                            midpoint = jnp.where(narrowed, 0.5 * (sigma_anchor + cur_sig), cur_sig)
                            model.delta_sigma = nnx.Param(midpoint - sigma_base)
                            g_t, s_t = nnx.split((model, optimizer))
                            h1_sg = half_map_gradient(g_t, s_t, half1_data, data, loss_weights["smooth"])
                            h2_sg = half_map_gradient(g_t, s_t, half2_data, data, loss_weights["smooth"])
                            supported = (h1_sg.delta_sigma.get_value() > 0) & (h2_sg.delta_sigma.get_value() > 0)
                            reset = narrowed & ~supported
                            cur_sig = jnp.where(reset, sigma_anchor, cur_sig)
                            print(f"\n[Sigma evidence] narrowed {int(jnp.sum(narrowed))} / {len(cur_sig)} "
                                  f"| supported by both halves {int(jnp.sum(narrowed & supported))} "
                                  f"| reset {int(jnp.sum(reset))}", flush=True)
                    else:
                        cur_sig = jnp.maximum(model.get_sigmas(clip=False), sigma_soft_min)
                    model.delta_sigma = nnx.Param(cur_sig - sigma_base)

                polish_steps = (max_iterations - i) if (i + n_iterations) > densify_stop else 0
                optimizer = adapt_merge_gaussians(
                    model, grads, h1_grads, h2_grads, subkey, target_peak=target_peak,
                    mask=active_mask, max_gaussians=max_gaussians, merge_spacing_px=detail_spacing_px,
                    lr=learning_rate * (0.05 ** (i / max_iterations)), polish_steps=polish_steps,
                    min_sigma=sigma_soft_min if i <= freeze_steps else sigma_hard_min,
                )
                current_k = len(model.means.get_value())
                if local_sigma:
                    sigma_anchor = model.get_sigmas(clip=True)
                graphdef, state = nnx.split((model, optimizer))

            # Recalibrate loss weights at initialization, missing-cone onset, and every topology update
            need_full_cal = (i == 0) or is_densify
            need_mc_cal = mc_active and (i == mc_start) and not need_full_cal
            if need_full_cal or need_mc_cal:
                aux_cal = sharpening_step_volume(
                    graphdef, state, data, loss_weights, sigma_bounds, sigma_grad_scales,
                    fill_weight, mode="aux", use_missing_cone=use_missing_cone, n_shells=n_shells,
                )
                new_weights = recalibrate_weights(aux_cal, use_missing_cone)
                loss_weights = new_weights if need_full_cal else {
                    **loss_weights, "mc_swd": new_weights["mc_swd"], "mc_eq": new_weights["mc_eq"],
                }

            loss_val, aux, grads, state = sharpening_step_volume(
                graphdef, state, data, loss_weights, sigma_bounds, sigma_grad_scales,
                fill_weight, mode="step", use_missing_cone=use_missing_cone, n_shells=n_shells,
            )

            if i % log_every == 0 or is_densify or i == max_iterations - 1:
                m_log, _ = nnx.merge(graphdef, state)
                sig_str = f"{float(jax.nn.softplus(m_log.sigma_param.get_value())[0]):.3f}"
                if local_sigma:
                    sig_str += f" loc {sigma_summary(m_log.get_sigmas(clip=True))}"
                mc_str = (
                    f" | MC: fill={100.0 * float(aux['mc_fill']):.0f}% swd={float(aux['mc_swd']):.4f} "
                    f"und={float(aux['mc_under']):.4f} cap={float(aux['mc_cap']):.4f}"
                    if use_missing_cone else ""
                )
                pbar.set_postfix_str(
                    f"| Tot: {float(loss_val):.5f} | K: {current_k:04d} | sig: {sig_str} "
                    f"| REC: {float(aux['recon']):.5f} | SMO: {float(loss_weights['smooth'] * aux['smooth']):.5f}{mc_str} "
                    f"| BND: {float(loss_weights['bound'] * aux['bound']):.5f} | SIG: {float(loss_weights['sigma'] * aux['sigma']):.5f}"
                )
            pbar.update(1)

    # Final pruning & rescaling back to input intensity units
    model, _ = nnx.merge(graphdef, state)
    means = model.means.get_value()
    positive_weights = nnx.relu(model.weights.get_value())
    keep = prune_mask(means, positive_weights, active_mask, grid_size)

    model.means = nnx.Param(means[keep])
    model.weights = nnx.Param(positive_weights[keep] * intensity_scale)
    if local_sigma:
        model.delta_sigma = nnx.Param(model.delta_sigma.get_value()[keep])
    model.update_config()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", type=str, required=True)
    parser.add_argument("--half_map_1", type=str, required=True)
    parser.add_argument("--half_map_2", type=str, required=True)
    parser.add_argument("--sr", type=float, required=True)
    parser.add_argument("--l1_weight", required=False, type=float, default=0.2)
    parser.add_argument("--power_boost", required=False, type=float, default=3.0)
    parser.add_argument("--output_gain", required=False, type=float, default=0.0)
    parser.add_argument("--max_iterations", required=False, type=int, default=10000)
    parser.add_argument("--max_gaussians", required=False, type=int, default=100000)
    parser.add_argument("--output_path", required=True, type=str)
    args, _ = parser.parse_known_args()

    os.makedirs(args.output_path, exist_ok=True)
    mask_data = ImageHandler(args.mask).getData()
    half1_raw = ImageHandler(args.half_map_1).getData()
    half2_raw = ImageHandler(args.half_map_2).getData()

    # Dilate and soften the binary mask (~3 A falloff) to prevent sharp-edge correlation bias in 3D-FSC
    pad_sigma_px = max(3.0 / args.sr, 2.0)
    mask_fsc = gaussian_filter((distance_transform_edt(mask_data < 0.5) <= 2.0 * pad_sigma_px).astype(np.float32), sigma=pad_sigma_px)
    half1_soft, half2_soft = half1_raw * mask_fsc, half2_raw * mask_fsc
    consensus_soft = 0.5 * (half1_soft + half2_soft)

    _, fsc_info = compute_fsc_weight(
        half1=half1_raw, half2=half2_raw, mask=mask_fsc, mode="wiener_deconv", n_cones=250,
        cone_angle=20.0, phase_randomize=True, hard_cones=True, sr=args.sr,
        low_res=10.0, power_boost=args.power_boost,
    )
    save_fourier_3dfsc(fsc_info["wiener_c2"], os.path.join(args.output_path, "3dfsc.mrc"))

    deconv = prepare_sharpening_operators(
        fsc_info, grid_size=half1_raw.shape[0], sr=args.sr,
        power_boost=args.power_boost, output_gain=args.output_gain, fit_gain=0.0,
    )

    # Set Nyquist-rate Gaussian spacings from global resolution (init) and best directional resolution (merge cell)
    init_spacing_px = max(0.5 * (deconv["res_A"] / args.sr), 1.0)
    detail_spacing_px = max(0.5 * (deconv["best_res_A"] / args.sr), 1.0)
    print(f"{bcolors.OKBLUE}Gaussian spacing: global {deconv['res_A']:.2f} A ({init_spacing_px:.2f} px init) "
          f"| best dir {deconv['best_res_A']:.2f} A ({0.5 * detail_spacing_px:.2f} px merge cell){bcolors.ENDC}")

    model = sharp_volume(
        consensus_soft, half1_soft, half2_soft, deconv=deconv, mask=mask_data,
        l1_weight=args.l1_weight, max_iterations=args.max_iterations, learning_rate=0.01,
        max_gaussians=args.max_gaussians, init_spacing_px=init_spacing_px,
        detail_spacing_px=detail_spacing_px, local_sigma=True, sigma_level_ratio=1.45, log_every=1,
    )

    vol_splatted = np.array(model(no_ringing=True))
    ImageHandler().write(vol_splatted, os.path.join(args.output_path, "consensus_volume.mrc"), overwrite=True, sr=args.sr)
    ImageHandler().write(np.array(model(place_deltas=True)), os.path.join(args.output_path, "consensus_volume_deltas.mrc"), overwrite=True, sr=args.sr)
    plot_3dfsc_and_cone_fill(consensus_soft, vol_splatted, deconv, args.sr, os.path.join(args.output_path, "3dfsc_and_cone_fill.png"), mask=mask_data)


if __name__ == "__main__":
    main()