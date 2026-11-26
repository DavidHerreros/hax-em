import os, sys
import numpy as np
import jax
import optax
import jax.numpy as jnp
from flax import nnx
from functools import partial
from scipy.ndimage import gaussian_filter, distance_transform_edt
from tqdm import tqdm
from xmipp_metadata.image_handler import ImageHandler
from cuml.neighbors.nearest_neighbors import NearestNeighbors
from hax.utils import *
from hax.utils.fsc import hermitian_multiplicity
from hax.programs.gaussian_volume_fitting import GaussianSplatModel


def inv_softplus(x):
    x = jnp.asarray(x, dtype=jnp.float32)
    return jnp.where(x > 20.0, x, jnp.log(jnp.expm1(jnp.maximum(x, 1e-6))))


def estimate_init_gauss(volume, mask, max_gaussians, spacing_px):
    coords_zyx = np.argwhere(mask > 0.0)
    pos_density = np.clip(volume[coords_zyx[:, 0], coords_zyx[:, 1], coords_zyx[:, 2]], 0.0, None)
    total_mass = float(np.sum(pos_density))
    sample_prob = np.ones_like(pos_density) / len(pos_density) if total_mass < 1e-6 else pos_density / total_mass

    n_active = len(coords_zyx)
    n_init = min(int(n_active / spacing_px ** 3), max_gaussians)
    sampled_zyx = coords_zyx[np.random.choice(n_active, size=n_init, replace=False, p=sample_prob)]
    weights = np.full(n_init, total_mass / n_init, dtype=np.float32)

    half_grid = 0.5 * volume.shape[0]
    # Model coordinates use (x, y, z) normalized to [-1, 1]
    means_xyz = (sampled_zyx[:, [2, 1, 0]].astype(np.float32) - half_grid) / half_grid

    distances, _ = NearestNeighbors(n_neighbors=2).fit(means_xyz).kneighbors(means_xyz)
    optimal_sigma_px = float(np.mean(distances[:, 1]) * half_grid)
    return {"means": means_xyz, "weights": weights}, optimal_sigma_px


def inside_mask(means_xyz, mask, grid_size):
    voxel_xyz = jnp.clip(jnp.round(means_xyz * 0.5 * grid_size + 0.5 * grid_size).astype(jnp.int32), 0, grid_size - 1)
    return mask[voxel_xyz[:, 2], voxel_xyz[:, 1], voxel_xyz[:, 0]] > 0


def discrete_kernel_peak(sigma_px, grid_size):
    offsets = jnp.arange(grid_size) - grid_size // 2
    sigmas = jnp.atleast_1d(sigma_px)[:, None]
    peak = (1.0 / jnp.sum(jnp.exp(-0.5 * (offsets[None, :] ** 2) / (sigmas ** 2)), axis=1)) ** 3
    return peak[0] if jnp.ndim(sigma_px) == 0 else peak


def sigma_ladder(sigma_lo, sigma_hi, ratio=1.35):
    n_levels = max(int(np.ceil(np.log(sigma_hi / sigma_lo) / np.log(ratio))) + 1, 2)
    return tuple(float(sigma_lo * (sigma_hi / sigma_lo) ** (lvl / (n_levels - 1))) for lvl in range(n_levels))


def sigma_summary(sigmas):
    arr = np.asarray(sigmas)
    return f"{np.percentile(arr, 5):.2f}/{np.median(arr):.2f}/{np.percentile(arr, 95):.2f}"


def _missing_cone_loss(recon_ft, mc, n_shells, vol_shape):
    """Orthogonal amplitude (shell log-power) + phase/edge (scale-free 1D Wasserstein) prior in the null space."""
    ft_band = recon_ft * mc["taper"]
    ft_null = jax.lax.stop_gradient(ft_band * mc["gate"]) + ft_band * (1.0 - mc["gate"])

    # 1. Per-shell log-power isotropy (matches missing-cone amplitude to well-measured reference; fixes B_iso)
    ft_active = ft_null.ravel()[mc["active_idx"]]
    power_active = ft_active.real ** 2 + ft_active.imag ** 2
    power_measured = jax.lax.stop_gradient(
        jax.ops.segment_sum(mc["measured_weights"] * power_active, mc["active_shell"], num_segments=n_shells)
        / jnp.maximum(mc["measured_count"], 1.0)
    )
    power_missing = (
        jax.ops.segment_sum(mc["missing_weights"] * power_active, mc["active_shell"], num_segments=n_shells)
        / jnp.maximum(mc["missing_count"], 1.0)
    )
    eps = 1e-4 * power_measured + 1e-12
    loss_amp = jnp.sum(mc["valid_shells"] * (jnp.log(power_missing + eps) - jnp.log(power_measured + eps)) ** 2) / mc["n_valid_shells"]

    # 2. Scale-free 1D Sliced Wasserstein on bandpass directional derivatives (fixes phases/streaking)
    proj_k = lambda axis: mc["freq_z"] * axis[0] + mc["freq_y"] * axis[1] + mc["freq_x"] * axis[2]
    deriv_band = jnp.complex64(1j) * mc["bandpass"]

    ft_deriv_missing = deriv_band * proj_k(mc["missing_axis_zyx"]) * ft_null
    ft_deriv_ref_base = jax.lax.stop_gradient(deriv_band * ft_band)
    ft_deriv_refs = jnp.stack(
        [proj_k(mc["ref_axis_1_zyx"]) * ft_deriv_ref_base, proj_k(mc["ref_axis_2_zyx"]) * ft_deriv_ref_base], axis=0
    )

    sample_idx = mc["mask_sample_idx"]
    deriv_missing = jnp.fft.irfftn(ft_deriv_missing, s=vol_shape).ravel()[sample_idx]
    deriv_refs = jax.lax.stop_gradient(
        jnp.fft.irfftn(ft_deriv_refs, s=vol_shape, axes=(-3, -2, -1))
    ).reshape(2, -1)[:, sample_idx]

    sorted_unit_rms = lambda arr: jnp.sort(arr) / jnp.sqrt(jnp.mean(arr ** 2) + 1e-12)
    q_missing = sorted_unit_rms(deriv_missing)
    q_ref_1, q_ref_2 = sorted_unit_rms(deriv_refs[0]), sorted_unit_rms(deriv_refs[1])
    # Symmetrize quantiles so the target is invariant to eigenvector sign flips
    q_ref = mc["ref_weight_1"] * 0.5 * (q_ref_1 - q_ref_1[::-1]) + mc["ref_weight_2"] * 0.5 * (q_ref_2 - q_ref_2[::-1])
    loss_phase = jnp.mean((q_missing - q_ref) ** 2)

    return loss_amp + 3.0 * loss_phase, loss_amp, loss_phase


def adapt_merge_gaussians(model, grads, h1_grads, h2_grads, key, target_peak, mask,
                          max_gaussians=50000, merge_spacing_px=2.0, lr=0.01, polish_steps=0,
                          missing_axis_xyz=None):
    grid_size = model.grid_size
    has_local = model.delta_sigma is not None
    levels = model.sigma_levels

    means = model.means.get_value()
    positive_weights = nnx.relu(model.weights.get_value())
    sigma_global = jax.nn.softplus(model.sigma_param.get_value())[0]

    # Prune dead/outside Gaussians using median strictly over positive weights
    median_weight = jnp.nan_to_num(jnp.nanmedian(jnp.where(positive_weights > 0, positive_weights, jnp.nan)), nan=0.0)
    keep_mask = (positive_weights > median_weight * 0.005) & inside_mask(means, mask, grid_size)

    means = means[keep_mask]
    positive_weights = positive_weights[keep_mask]
    grad_means = grads.means.get_value()[keep_mask]
    grad_h1 = h1_grads.means.get_value()[keep_mask]
    grad_h2 = h2_grads.means.get_value()[keep_mask]

    if has_local:
        sigmas = model.get_sigmas(clip=True)[keep_mask]
        peak_sigma = jnp.maximum(sigmas, 0.5 * merge_spacing_px)
    else:
        peak_sigma = jnp.maximum(sigma_global, 0.5 * merge_spacing_px)
    kernel_peak = discrete_kernel_peak(peak_sigma, grid_size)

    # Spatial-hash merge of low-gradient neighbors (protects high-gradient & missing-cone Gaussians)
    cell_px = 0.5 * merge_spacing_px if merge_spacing_px is not None else jnp.clip(0.5 * sigma_global, 0.2, 0.6)
    cell_coords = jnp.round(means / (cell_px * (2.0 / grid_size))).astype(jnp.int32)
    cell_coords -= jnp.min(cell_coords, axis=0)
    cell_dims = jnp.max(cell_coords, axis=0) + 1

    cell_ids = (
        cell_coords[:, 0]
        + cell_coords[:, 1] * cell_dims[0]
        + cell_coords[:, 2] * (cell_dims[0] * cell_dims[1])
    )
    unique_safe_ids = (cell_dims[0] * cell_dims[1] * cell_dims[2]) + jnp.arange(means.shape[0])

    grad_norm_pre = jnp.linalg.norm(grad_means, axis=-1)
    group_ids = jnp.where(grad_norm_pre < jnp.mean(grad_norm_pre), cell_ids, unique_safe_ids)

    _, pre_inv = jnp.unique(group_ids, return_inverse=True)
    pre_mass = jax.ops.segment_sum(positive_weights, pre_inv, num_segments=means.shape[0])
    group_ids = jnp.where(pre_mass[pre_inv] * kernel_peak > (target_peak * 1.5), unique_safe_ids, group_ids)

    unique_groups, group_inv = jnp.unique(group_ids, return_inverse=True)
    n_groups = int(unique_groups.shape[0])

    merged_weights = jax.ops.segment_sum(positive_weights, group_inv, num_segments=n_groups)
    safe_weights = jnp.where(merged_weights > 0, merged_weights, 1.0)
    merged_means = jax.ops.segment_sum(means * positive_weights[:, None], group_inv, num_segments=n_groups) / safe_weights[:, None]

    if has_local:
        offset_px = (means - merged_means[group_inv]) * (0.5 * grid_size)
        second_moment = positive_weights * (sigmas ** 2 + jnp.sum(offset_px ** 2, axis=-1) / 3.0)
        merged_var = jax.ops.segment_sum(second_moment, group_inv, num_segments=n_groups) / safe_weights
        fallback_var = jax.ops.segment_max(sigmas ** 2, group_inv, num_segments=n_groups)
        merged_sigmas = jnp.clip(jnp.sqrt(jnp.where(merged_weights > 0, merged_var, fallback_var)), levels[0], levels[-1])
        kernel_peak = discrete_kernel_peak(jnp.maximum(merged_sigmas, 0.5 * merge_spacing_px), grid_size)

    # Split selection: half-map coherent gradients, missing-cone axis gradients, or exploding peaks
    merged_grads = jax.ops.segment_sum(grad_means, group_inv, num_segments=n_groups)
    merged_grad_norm = jnp.linalg.norm(merged_grads, axis=-1)
    normalized_grads = merged_grad_norm / (target_peak + 1e-8)

    merged_grad_h1 = jax.ops.segment_sum(grad_h1, group_inv, num_segments=n_groups)
    merged_grad_h2 = jax.ops.segment_sum(grad_h2, group_inv, num_segments=n_groups)
    is_coherent = jnp.sum(merged_grad_h1 * merged_grad_h2, axis=-1) > 0
    if missing_axis_xyz is not None:
        axis_alignment = jnp.abs(jnp.sum(merged_grads * missing_axis_xyz[None, :], axis=-1)) / (merged_grad_norm + 1e-8)
        is_valid_split = is_coherent | (axis_alignment > 0.7)
    else:
        is_valid_split = is_coherent

    peak_density = merged_weights * kernel_peak
    is_exploding = peak_density > (target_peak * 1.5)
    is_signal = peak_density > (target_peak * 0.01)
    split_mask = ((normalized_grads >= jnp.percentile(normalized_grads, 95.0)) & is_signal & is_valid_split) | is_exploding

    budget = max(int(max_gaussians) - n_groups, 0)
    if int(jnp.sum(split_mask)) > budget:
        top_idx = jnp.argsort(-jnp.where(split_mask, normalized_grads, -jnp.inf))[:budget]
        split_mask = jnp.zeros_like(split_mask).at[top_idx].set(True) & split_mask

    keep_unsplit = ~split_mask
    new_means = [merged_means[keep_unsplit]]
    new_weights = [merged_weights[keep_unsplit]]
    new_sigmas = [merged_sigmas[keep_unsplit]] if has_local else None

    n_split = int(jnp.sum(split_mask))
    if n_split > 0:
        split_means = merged_means[split_mask]
        split_weights = merged_weights[split_mask] * 0.5

        # Directed moment-conserving split along the active gradient (breaks streaks along u & sharpens ridges)
        split_grads = merged_grads[split_mask]
        split_grad_norm = jnp.linalg.norm(split_grads, axis=-1, keepdims=True)
        rand_dir = jax.random.normal(key, split_means.shape)
        rand_dir = rand_dir / (jnp.linalg.norm(rand_dir, axis=-1, keepdims=True) + 1e-8)
        split_dir = jnp.where(split_grad_norm > 1e-8, split_grads / (split_grad_norm + 1e-8) + 0.15 * rand_dir, rand_dir)
        split_dir = split_dir / (jnp.linalg.norm(split_dir, axis=-1, keepdims=True) + 1e-8)

        split_sigma = merged_sigmas[split_mask, None] if has_local else sigma_global
        offset = split_dir * (0.35 * split_sigma / (0.5 * grid_size))
        new_means.extend([split_means - offset, split_means + offset])
        new_weights.extend([split_weights, split_weights])

        if has_local:
            offset_px_sq = jnp.sum((offset * (0.5 * grid_size)) ** 2, axis=-1)
            child_sigmas = jnp.sqrt(jnp.maximum(merged_sigmas[split_mask] ** 2 - offset_px_sq / 3.0, levels[0] ** 2))
            new_sigmas.extend([child_sigmas, child_sigmas])

    model.means = nnx.Param(jnp.concatenate(new_means, axis=0))
    model.weights = nnx.Param(jnp.concatenate(new_weights, axis=0))

    sig_msg = ""
    if has_local:
        final_sigmas = jnp.concatenate(new_sigmas, axis=0)
        median_sigma = jnp.clip(jnp.median(final_sigmas), levels[0], levels[-1])
        model.sigma_param = nnx.Param(jnp.array([inv_softplus(median_sigma)], dtype=jnp.float32))
        model.delta_sigma = nnx.Param((final_sigmas - median_sigma).astype(jnp.float32))
        sig_msg = f"| global {float(median_sigma):.2f} / local {sigma_summary(final_sigmas)} px (p5/med/p95)"

    print(f"\n[Densify] K {int(keep_mask.shape[0])} -> {int(model.means.get_value().shape[0])} "
          f"| pruned {int(jnp.sum(~keep_mask))} merged {int(means.shape[0] - n_groups)} "
          f"split {n_split} (exploding {int(jnp.sum(is_exploding))}) {sig_msg}", flush=True)

    if polish_steps > 50:
        schedule = optax.warmup_cosine_decay_schedule(0.0, lr, 50, polish_steps, lr * 0.05)
    else:
        schedule = optax.linear_schedule(init_value=0.0, end_value=lr, transition_steps=50)
    return nnx.Optimizer(model, optax.adam(schedule), wrt=nnx.Param)


@partial(jax.jit, static_argnames=("update", "freeze_local_sigma", "use_missing_cone", "n_shells"))
def sharpening_step_volume(graphdef, state, half1_data, half2_data, mask, loss_weights,
                           forward_weight, smooth_grad_weight, missing_cone, l1_weight, sigma_bounds,
                           update=True, freeze_local_sigma=False, use_missing_cone=False, n_shells=1):
    model, optimizer = nnx.merge(graphdef, state)

    def loss_fn(model):
        recon_ft = model(no_ringing=True, return_ft=True)
        active_voxels = jnp.maximum(1.0, jnp.sum(mask))

        recon_blur = jnp.fft.irfftn(recon_ft * forward_weight, s=half1_data.shape) * mask
        target_mean = 0.5 * (half1_data + half2_data)
        residual = recon_blur - target_mean

        l1_cross = 0.5 * (jnp.sum(jnp.abs(recon_blur - half1_data)) + jnp.sum(jnp.abs(recon_blur - half2_data))) / active_voxels
        l2_data = jnp.sum(residual ** 2) / active_voxels
        data_rms = jnp.sqrt(jnp.sum(target_mean ** 2) / active_voxels + 1e-12)
        recon_loss = l1_weight * (data_rms * l1_cross) + (1.0 - l1_weight) * l2_data

        residual_ft = jnp.fft.rfftn(residual)
        raw_smooth = jnp.sum(smooth_grad_weight * (residual_ft.real ** 2 + residual_ft.imag ** 2)) / active_voxels

        if use_missing_cone:
            raw_mc, mc_amp, mc_phase = _missing_cone_loss(recon_ft, missing_cone, n_shells, half1_data.shape)
        else:
            raw_mc = mc_amp = mc_phase = jnp.float32(0.0)

        raw_bound = jnp.mean(nnx.relu(jnp.abs(model.means.get_value()) - 0.9) ** 2)
        sigmas = model.get_sigmas(clip=False)
        raw_sigma = jnp.mean(nnx.relu(sigmas - sigma_bounds[1]) ** 2 + nnx.relu(sigma_bounds[0] - sigmas) ** 2)

        smooth_loss = loss_weights["smooth"] * raw_smooth
        mc_loss = loss_weights["mc"] * raw_mc
        bound_loss = loss_weights["bound"] * raw_bound
        sigma_loss = loss_weights["sigma"] * raw_sigma
        total_loss = recon_loss + smooth_loss + mc_loss + bound_loss + sigma_loss
        return total_loss, {
            "recon": recon_loss, "smooth": smooth_loss, "mc": mc_loss,
            "mc_amp": mc_amp, "mc_phase": mc_phase,
            "bound": bound_loss, "sigma": sigma_loss,
            "raw_smooth": raw_smooth, "raw_bound": raw_bound, "raw_sigma": raw_sigma,
        }

    (loss_val, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)

    if update:
        if model.delta_sigma is not None:
            grads = jax.tree_util.tree_map_with_path(
                lambda path, g: (jnp.zeros_like(g) if freeze_local_sigma else g - jnp.mean(g))
                if any(getattr(p, "key", getattr(p, "name", None)) == "delta_sigma" for p in path) else g,
                grads,
            )
        optimizer.update(model, grads)
        state = nnx.state((model, optimizer))

    return loss_val, aux, grads, state


def sharp_volume(consensus_vol, half1_vol, half2_vol, deconv, mask=None, l1_weight=0.2, mc_weight=0.05,
                 n_iterations=1000, max_iterations=5000, learning_rate=0.01, max_gaussians=50000,
                 init_spacing_px=2.0, detail_spacing_px=2.0, local_sigma=False, sigma_level_ratio=1.45):
    grid_size = consensus_vol.shape[0]
    inside = np.asarray(mask) > 0 if mask is not None else np.ones(consensus_vol.shape, bool)
    intensity_scale = float(np.percentile(np.asarray(consensus_vol)[inside], 99))
    if not intensity_scale > 0:
        intensity_scale = float(np.max(np.abs(np.asarray(consensus_vol)))) or 1.0

    consensus_vol = consensus_vol / intensity_scale
    half1_vol = half1_vol / intensity_scale
    half2_vol = half2_vol / intensity_scale

    sigma_min = max(detail_spacing_px / 3.0, 0.45)
    sigma_max = max(2.5, 1.5 * init_spacing_px)
    sigma_bounds = jnp.array([sigma_min, sigma_max], dtype=jnp.float32)
    levels = sigma_ladder(sigma_min, 1.25 * sigma_max, sigma_level_ratio) if local_sigma else None
    print(f"{bcolors.OKBLUE}Sigma bounds: {sigma_min:.2f} - {sigma_max:.2f} px{bcolors.ENDC}")

    rngs = nnx.Rngs(42)
    if mask is not None:
        manual_init, opt_sigma = estimate_init_gauss(consensus_vol, mask, max_gaussians, init_spacing_px)
        active_mask = jnp.array(mask, dtype=jnp.float32)
        model = GaussianSplatModel(
            manual_init=manual_init, sigma=float(inv_softplus(max(opt_sigma, sigma_min))),
            grid_size=grid_size, sigma_levels=levels, rngs=rngs
        )
    else:
        active_mask = jnp.ones_like(consensus_vol, dtype=jnp.float32)
        model = GaussianSplatModel(
            n_init=1000, sigma=float(inv_softplus(1.0)),
            grid_size=grid_size, sigma_levels=levels, rngs=rngs
        )

    optimizer = nnx.Optimizer(model, optax.adam(learning_rate), wrt=nnx.Param)
    sigma_anchor = model.get_sigmas(clip=True) if local_sigma else None
    if local_sigma:
        print(f"{bcolors.OKBLUE}Local sigma: {len(levels)} levels {levels[0]:.2f} - {levels[-1]:.2f} px "
              f"(ratio {levels[1] / levels[0]:.2f}), init {float(jax.nn.softplus(model.sigma_param.get_value())[0]):.2f} px{bcolors.ENDC}")

    forward_weight = deconv["forward_weight"]
    target_weight = deconv["target_weight"]

    # Smoothed-gradient residual metric (bandpass peaked at 2*detail_spacing_px)
    smooth_sigma_px = detail_spacing_px / np.pi
    freq_z = np.fft.fftfreq(grid_size)[:, None, None]
    freq_y = np.fft.fftfreq(grid_size)[None, :, None]
    freq_x = np.fft.rfftfreq(grid_size)[None, None, :]
    freq_sq = freq_z ** 2 + freq_y ** 2 + freq_x ** 2
    smooth_grad_weight = (
        (4.0 * np.pi ** 2) * freq_sq * np.exp(-4.0 * np.pi ** 2 * (smooth_sigma_px ** 2) * freq_sq) / float(grid_size) ** 3
    )
    smooth_grad_weight = jnp.asarray(hermitian_multiplicity(grid_size) * smooth_grad_weight, dtype=jnp.float32)
    print(f"{bcolors.OKBLUE}Residual metric: smoothed gradient, s {smooth_sigma_px:.2f} px "
          f"(peak at {2.0 * np.pi * smooth_sigma_px:.2f} px){bcolors.ENDC}")

    # Missing-cone null-space prior setup (auto-disabled on isotropic maps)
    mc_plan = deconv["missing_cone"]
    mc_active = bool(mc_plan["active"] and mc_weight > 0.0)
    n_shells = int(mc_plan["n_shells"])
    if mc_active:
        inside_indices = np.flatnonzero(inside.ravel())
        if inside_indices.size > 32768:
            inside_indices = np.random.default_rng(42).choice(inside_indices, size=32768, replace=False)
        missing_cone = {
            **{k: mc_plan[k] for k in (
                "gate", "taper", "bandpass", "active_idx", "active_shell",
                "measured_weights", "missing_weights", "measured_count",
                "missing_count", "valid_shells", "n_valid_shells",
            )},
            "missing_axis_zyx": jnp.asarray(mc_plan["missing_axis_zyx"], dtype=jnp.float32),
            "ref_axis_1_zyx": jnp.asarray(mc_plan["ref_axis_1_zyx"], dtype=jnp.float32),
            "ref_axis_2_zyx": jnp.asarray(mc_plan["ref_axis_2_zyx"], dtype=jnp.float32),
            "ref_weight_1": jnp.float32(mc_plan["ref_weight_1"]),
            "ref_weight_2": jnp.float32(mc_plan["ref_weight_2"]),
            "freq_z": jnp.asarray(freq_z, dtype=jnp.float32),
            "freq_y": jnp.asarray(freq_y, dtype=jnp.float32),
            "freq_x": jnp.asarray(freq_x, dtype=jnp.float32),
            "mask_sample_idx": jnp.asarray(inside_indices, dtype=jnp.int32),
        }
        # Flip (z, y, x) -> (x, y, z) to match model.means coordinates
        missing_axis_xyz = jnp.asarray(mc_plan["missing_axis_zyx"][::-1], dtype=jnp.float32)
        print(f"{bcolors.OKBLUE}Missing-cone recovery: axis (z,y,x)={np.round(mc_plan['missing_axis_zyx'], 2)} "
              f"| miss {mc_plan['missing_fraction']:.1%} | gate u/v={mc_plan['gate_missing']:.2f}/{mc_plan['gate_ref']:.2f} "
              f"| band <= {mc_plan['low_res_A']:.1f} A (mc_weight {mc_weight:.3f}){bcolors.ENDC}")
    else:
        missing_cone, missing_axis_xyz = None, None

    apply_filter = lambda vol, w: jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(vol)) * w, s=vol.shape) * active_mask
    deconv_ref = np.asarray(apply_filter(consensus_vol, deconv["gain_out"]))
    peak_p999 = float(np.percentile(deconv_ref[inside], 99.9))
    target_peak = jnp.float32(peak_p999 if peak_p999 > 0 else float(np.max(deconv_ref)))

    half1_data = apply_filter(half1_vol, target_weight)
    half2_data = apply_filter(half2_vol, target_weight)

    ratios_dict = {"smooth": 1.0, "bound": 1.0, "sigma": 1.0}
    zero_f32 = jnp.float32(0.0)
    loss_weights = {**{k: jnp.float32(1.0) for k in ratios_dict}, "mc": zero_f32}

    def recalibrate_weights(aux):
        recon = float(aux["recon"])
        out = {"mc": jnp.float32(recon * mc_weight if mc_active else 0.0)}
        for name, ratio in ratios_dict.items():
            raw_val = float(aux[f"raw_{name}"])
            denom = max(raw_val, 0.05) if name in ("bound", "sigma") else max(raw_val, 1e-8)
            out[name] = jnp.float32(recon * ratio / denom)
        return out

    l1_weight_j = jnp.float32(l1_weight)
    freeze_steps = min(n_iterations, max_iterations // 3)
    densify_stop = int(0.75 * max_iterations)

    print(f"\n{bcolors.OKCYAN}###### Starting Adaptive Fit on {grid_size}^3 volume... ######{bcolors.ENDC}")
    graphdef, state = nnx.split((model, optimizer))
    current_k = int(model.means.get_value().shape[0])
    k_history = []
    key = jax.random.PRNGKey(42)

    pbar = tqdm(range(max_iterations), desc="Fitting volume", file=sys.stdout, ascii=" >=", colour="green",
                bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

    with pbar:
        for i in range(max_iterations):
            is_densify = (i > 0 and i % n_iterations == 0 and i <= densify_stop)
            freeze_local = local_sigma and (i < freeze_steps)
            use_missing_cone = mc_active and (i >= freeze_steps)

            step_args = (active_mask, loss_weights, forward_weight, smooth_grad_weight, missing_cone, l1_weight_j, sigma_bounds)
            # Zero shared priors when measuring independent half-map gradients
            eval_weights = {"smooth": loss_weights["smooth"], "bound": zero_f32, "sigma": zero_f32, "mc": zero_f32}
            eval_args = (active_mask, eval_weights, forward_weight, smooth_grad_weight, missing_cone, zero_f32, sigma_bounds)

            if is_densify:
                key, subkey = jax.random.split(key)
                current_lr = learning_rate * (0.05 ** (i / max_iterations))
                model, optimizer = nnx.merge(graphdef, state)

                if local_sigma:
                    sigma_base = jax.nn.softplus(model.sigma_param.get_value())[0]
                    current_sigmas = jnp.maximum(model.get_sigmas(clip=False), 1.001 * levels[0])
                    narrowed = current_sigmas < sigma_anchor
                    # Midpoint test: L_m(current) < L_m(anchor) <=> grad_m(midpoint) > 0 for both halves
                    test_sigmas = jnp.where(narrowed, 0.5 * (sigma_anchor + current_sigmas), current_sigmas) if i > freeze_steps else current_sigmas
                    model.delta_sigma = nnx.Param(test_sigmas - sigma_base)
                    graphdef, state = nnx.split((model, optimizer))

                _, _, h1_grads, _ = sharpening_step_volume(
                    graphdef, state, half1_data, half1_data, *eval_args,
                    update=False, use_missing_cone=False, n_shells=n_shells
                )
                _, _, h2_grads, _ = sharpening_step_volume(
                    graphdef, state, half2_data, half2_data, *eval_args,
                    update=False, use_missing_cone=False, n_shells=n_shells
                )

                if local_sigma:
                    if i > freeze_steps:
                        supported = (h1_grads.delta_sigma.get_value() > 0) & (h2_grads.delta_sigma.get_value() > 0)
                        reset = narrowed & ~supported
                        final_sigmas = jnp.where(reset, sigma_anchor, current_sigmas)
                        print(f"\n[Sigma evidence] narrowed {int(jnp.sum(narrowed))} / {current_k} "
                              f"| supported by both halves {int(jnp.sum(narrowed & supported))} "
                              f"| reset {int(jnp.sum(reset))}", flush=True)
                    else:
                        final_sigmas = current_sigmas
                    model.delta_sigma = nnx.Param(final_sigmas - sigma_base)

                polish_steps = (max_iterations - i) if (i + n_iterations) > densify_stop else 0
                optimizer = adapt_merge_gaussians(
                    model, grads, h1_grads, h2_grads, subkey, target_peak=target_peak,
                    mask=active_mask, max_gaussians=max_gaussians, merge_spacing_px=detail_spacing_px,
                    lr=current_lr, polish_steps=polish_steps,
                    missing_axis_xyz=missing_axis_xyz if use_missing_cone else None,
                )

                current_k = int(model.means.get_value().shape[0])
                if local_sigma:
                    sigma_anchor = model.get_sigmas(clip=True)
                graphdef, state = nnx.split((model, optimizer))

            if i == 0 or is_densify or (mc_active and i == freeze_steps):
                _, aux, _, _ = sharpening_step_volume(
                    graphdef, state, half1_data, half2_data, *step_args,
                    update=False, use_missing_cone=use_missing_cone, n_shells=n_shells
                )
                loss_weights = recalibrate_weights(aux)
                step_args = (active_mask, loss_weights, forward_weight, smooth_grad_weight, missing_cone, l1_weight_j, sigma_bounds)

            loss_val, aux, grads, state = sharpening_step_volume(
                graphdef, state, half1_data, half2_data, *step_args,
                update=True, freeze_local_sigma=freeze_local, use_missing_cone=use_missing_cone, n_shells=n_shells
            )

            if i % 1 == 0 or is_densify or i == max_iterations - 1:
                model, _ = nnx.merge(graphdef, state)
                sigma_now = float(jax.nn.softplus(model.sigma_param.get_value())[0])
                sig_str = f"{sigma_now:.3f}" + (f" loc {sigma_summary(model.get_sigmas(clip=True))}" if local_sigma else "")
                mc_str = f" | MC: a={float(aux['mc_amp']):.2f} p={float(aux['mc_phase']):.3f}" if use_missing_cone else ""
                pbar.set_postfix_str(
                    f"| Tot: {float(loss_val):.5f} | K: {current_k:04d} | sig: {sig_str} "
                    f"| REC: {float(aux['recon']):.5f} | SMO: {float(aux['smooth']):.5f}{mc_str} "
                    f"| BND: {float(aux['bound']):.5f} | SIG: {float(aux['sigma']):.5f}"
                )
            k_history.append(current_k)
            pbar.update(1)

    model, _ = nnx.merge(graphdef, state)

    # FINAL PRUNING
    means = model.means.get_value()
    weights = model.weights.get_value()
    positive_weights = nnx.relu(weights)
    median_weight = jnp.nan_to_num(jnp.nanmedian(jnp.where(positive_weights > 0, positive_weights, jnp.nan)), nan=0.0)
    keep_mask = (positive_weights > median_weight * 0.005) & inside_mask(means, active_mask, grid_size)

    model.means = nnx.Param(means[keep_mask])
    model.weights = nnx.Param(weights[keep_mask] * intensity_scale)
    if local_sigma:
        model.delta_sigma = nnx.Param(model.delta_sigma.get_value()[keep_mask])
    model.update_config()

    return model, k_history


def main():
    import argparse
    from hax.utils.fsc import compute_fsc_weight, save_fourier_3dfsc

    parser = argparse.ArgumentParser()
    parser.add_argument("--vol", type=str, required=True)
    parser.add_argument("--mask", type=str, required=True)
    parser.add_argument("--half_map_1", type=str, required=True)
    parser.add_argument("--half_map_2", type=str, required=True)
    parser.add_argument("--sr", type=float, required=True)
    parser.add_argument("--n_jobs", required=False, type=int, default=1)
    parser.add_argument("--l1_weight", required=False, type=float, default=0.2)
    parser.add_argument("--mc_weight", required=False, type=float, default=0.3)
    parser.add_argument("--power_boost", required=False, type=float, default=1.0)
    parser.add_argument("--output_gain", required=False, type=float, default=0.0,
                        help="gain of the Gaussian model (fit stays at fit_gain); 0 = no cap")
    parser.add_argument("--max_iterations", required=False, type=int, default=10000)
    parser.add_argument("--max_gaussians", required=False, type=int, default=100000)
    parser.add_argument("--load_images_to_ram", action='store_true')
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--ssd_scratch_folder", required=False, type=str)
    args, _ = parser.parse_known_args()

    mask_data = ImageHandler(args.mask).getData()
    half1_raw = ImageHandler(args.half_map_1).getData()
    half2_raw = ImageHandler(args.half_map_2).getData()

    pad_sigma_px = max(3.0 / args.sr, 2.0)
    grown_mask = distance_transform_edt(mask_data <= 0) <= (2.0 * pad_sigma_px)
    mask_fsc = gaussian_filter(grown_mask.astype(np.float32), sigma=pad_sigma_px)

    half1_soft = half1_raw * mask_fsc
    half2_soft = half2_raw * mask_fsc
    consensus_soft = 0.5 * (half1_soft + half2_soft)

    _, deconv = compute_fsc_weight(
        half1=half1_raw, half2=half2_raw, mask=mask_fsc, mode="wiener_deconv", n_cones=250,
        cone_angle=20.0, phase_randomize=True, hard_cones=True, sr=args.sr, max_gain=None,
        output_gain=args.output_gain, low_res=10.0, power_boost=args.power_boost,
    )

    save_fourier_3dfsc(deconv["wiener_c2"], "3dfsc.mrc")

    init_spacing_px = max(0.5 * (deconv["res_A"] / args.sr), 1.0)
    detail_spacing_px = max(0.5 * (deconv["best_res_A"] / args.sr), 1.0)
    print(f"{bcolors.OKBLUE}Gaussian spacing: global {deconv['res_A']:.2f} A ({init_spacing_px:.2f} px init) "
          f"| best dir {deconv['best_res_A']:.2f} A ({0.5 * detail_spacing_px:.2f} px merge cell){bcolors.ENDC}")

    model, _ = sharp_volume(
        consensus_soft, half1_soft, half2_soft, deconv=deconv, mask=mask_data,
        l1_weight=args.l1_weight, mc_weight=args.mc_weight,
        max_iterations=args.max_iterations, learning_rate=0.01,
        max_gaussians=args.max_gaussians, init_spacing_px=init_spacing_px,
        detail_spacing_px=detail_spacing_px, local_sigma=True, sigma_level_ratio=1.45,
    )

    vol_splatted = np.array(model(no_ringing=True))
    ImageHandler().write(vol_splatted, os.path.join(args.output_path, "consensus_volume.mrc"), overwrite=True, sr=args.sr)
    vol_deltas = np.array(model(place_deltas=True))
    ImageHandler().write(vol_deltas, os.path.join(args.output_path, "consensus_volume_deltas.mrc"), overwrite=True, sr=args.sr)


if __name__ == "__main__":
    main()