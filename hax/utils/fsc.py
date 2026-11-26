import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from xmipp_metadata.image_handler import ImageHandler
from hax.utils import *


def _rfft_freq_grids(grid_size):
    """Broadcastable (freq_z, freq_y, freq_x) in cycles/voxel matching jnp.fft.rfftn axis order."""
    freq_z = jnp.fft.fftfreq(grid_size)[:, None, None]
    freq_y = jnp.fft.fftfreq(grid_size)[None, :, None]
    freq_x = jnp.fft.rfftfreq(grid_size)[None, None, :]
    return freq_z, freq_y, freq_x


def _shell_index(grid_size):
    """Integer Fourier-shell index of every rfft voxel (0..n_shells-1 inside Nyquist, n_shells in corners)."""
    freq_z, freq_y, freq_x = _rfft_freq_grids(grid_size)
    radius_px = jnp.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2) * grid_size
    n_shells = grid_size // 2 + 1
    shell_idx = jnp.where(radius_px <= grid_size / 2.0, jnp.round(radius_px), n_shells).astype(jnp.int32)
    return shell_idx, n_shells


def hermitian_multiplicity(grid_size):
    """Multiplicity (1 on kx=0 and Nyquist planes, 2 elsewhere) for Parseval-consistent rfftn sums."""
    mult = 2.0 * jnp.ones((1, 1, grid_size // 2 + 1), dtype=jnp.float32)
    mult = mult.at[0, 0, 0].set(1.0)
    if grid_size % 2 == 0:
        mult = mult.at[0, 0, -1].set(1.0)
    return jnp.broadcast_to(mult, (grid_size, grid_size, grid_size // 2 + 1))


def _fibonacci_half_sphere(n_dirs):
    """Near-uniform unit directions on the upper hemisphere in (z, y, x) order."""
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    z = idx / n_dirs
    radial = np.sqrt(np.maximum(0.0, 1.0 - z ** 2))
    phi = np.pi * (1.0 + 5.0 ** 0.5) * idx
    dirs = np.stack([z, radial * np.cos(phi), radial * np.sin(phi)], axis=1)
    return jnp.asarray(dirs, dtype=jnp.float32)


def _cosine_ramp(values, start, end):
    t = np.clip((values - start) / max(end - start, 1e-12), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


@partial(jax.jit, static_argnames=("n_shells",))
def _shell_fsc(ft1, ft2, shell_idx, mult, n_shells):
    """Isotropic (spherically averaged) FSC curve."""
    flat_shell = shell_idx.ravel()
    shell_sum = lambda arr: jax.ops.segment_sum(arr.ravel(), flat_shell, num_segments=n_shells + 1)[:n_shells]
    cross = shell_sum(mult * (ft1.real * ft2.real + ft1.imag * ft2.imag))
    power1 = shell_sum(mult * (ft1.real ** 2 + ft1.imag ** 2))
    power2 = shell_sum(mult * (ft2.real ** 2 + ft2.imag ** 2))
    return cross / jnp.sqrt(power1 * power2 + 1e-20)


@partial(jax.jit, static_argnames=("n_shells",))
def _shell_crosspower(ft1, ft2, shell_idx, mult, n_shells):
    """Isotropic cross-power Re(F1 * F2*) per shell."""
    flat_shell = shell_idx.ravel()
    shell_sum = lambda arr: jax.ops.segment_sum(arr.ravel(), flat_shell, num_segments=n_shells + 1)[:n_shells]
    cross = shell_sum(mult * (ft1.real * ft2.real + ft1.imag * ft2.imag))
    return cross / jnp.maximum(shell_sum(mult), 1e-8)


def _cone_weight(cos_angle, cone_cos, cone_sigma, hard_cones):
    """Angular cone weight: hard binary cone or truncated Gaussian cone."""
    inside = cos_angle >= cone_cos
    if hard_cones:
        return inside.astype(jnp.float32)
    return jnp.exp(-0.5 * (jnp.arccos(cos_angle) / cone_sigma) ** 2) * inside


@partial(jax.jit, static_argnames=("n_shells", "grid_size", "hard_cones"))
def _directional_shell_fsc(ft1, ft2, dirs, shell_idx, mult, n_shells, grid_size,
                           cone_cos, cone_sigma, hard_cones=False):
    """Per-cone FSC and cross-power curves -> (n_dirs, n_shells)."""
    freq_z, freq_y, freq_x = _rfft_freq_grids(grid_size)
    radius = jnp.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2)
    safe_radius = jnp.where(radius > 0, radius, 1.0)

    cross_term = mult * (ft1.real * ft2.real + ft1.imag * ft2.imag)
    power1_term = mult * (ft1.real ** 2 + ft1.imag ** 2)
    power2_term = mult * (ft2.real ** 2 + ft2.imag ** 2)
    flat_shell = shell_idx.ravel()

    def scan_cone(carry, direction):
        cos_angle = jnp.clip(jnp.abs(freq_z * direction[0] + freq_y * direction[1] + freq_x * direction[2]) / safe_radius, 0.0, 1.0)
        cone_w = jnp.where(radius > 0, _cone_weight(cos_angle, cone_cos, cone_sigma, hard_cones), 1.0)
        shell_sum = lambda arr: jax.ops.segment_sum((cone_w * arr).ravel(), flat_shell, num_segments=n_shells + 1)[:n_shells]

        cross_sum = shell_sum(cross_term)
        weight_sum = shell_sum(cone_w * mult)
        fsc_curve = cross_sum / jnp.sqrt(shell_sum(power1_term) * shell_sum(power2_term) + 1e-20)
        fsc_curve = jnp.where(weight_sum < 0.1, 1.0, fsc_curve)
        cross_power = cross_sum / jnp.maximum(weight_sum, 1e-8)
        return carry, (fsc_curve, cross_power)

    _, (fsc_curves, cross_powers) = jax.lax.scan(scan_cone, None, dirs)
    return fsc_curves, cross_powers


@partial(jax.jit, static_argnames=("n_shells", "grid_size"))
def _fit_guinier_envelope(cross_powers, fsc_curves, n_shells, grid_size, sr,
                          res_thresh=0.143, low_res=10.0, n_iter=6):
    """Robust Huber-IRLS Guinier B-factor fit per cone from Re(F1 * F2*)."""
    shells = jnp.arange(n_shells)
    freq_inv_A = shells / (grid_size * sr)
    freq_sq = freq_inv_A ** 2
    min_shell = jnp.maximum(3, jnp.ceil((grid_size * sr) / low_res).astype(jnp.int32))

    def fit_cone(cross_power, fsc_curve):
        first_below = jnp.min(jnp.where((fsc_curve < res_thresh) & (shells >= 3), shells, n_shells))
        cutoff_shell = jnp.maximum(first_below - 1, min_shell)
        valid = (shells >= min_shell) & (shells <= cutoff_shell) & (cross_power > 1e-12)
        has_fit = jnp.sum(valid) >= 4

        log_power = jnp.log(jnp.maximum(cross_power, 1e-12))
        base_weights = valid.astype(jnp.float32)
        weights = base_weights
        slope = jnp.float32(0.0)

        for _ in range(n_iter):
            weight_sum = jnp.maximum(jnp.sum(weights), 1e-8)
            mean_x = jnp.sum(weights * freq_sq) / weight_sum
            mean_y = jnp.sum(weights * log_power) / weight_sum
            slope = jnp.sum(weights * (freq_sq - mean_x) * (log_power - mean_y)) / jnp.maximum(
                jnp.sum(weights * (freq_sq - mean_x) ** 2), 1e-12
            )
            residual = jnp.abs(log_power - (slope * freq_sq + (mean_y - slope * mean_x)))
            mad = jnp.maximum(1.4826 * jnp.nan_to_num(jnp.nanmedian(jnp.where(valid, residual, jnp.nan)), nan=0.05), 0.05)
            weights = base_weights / jnp.maximum(residual / (1.345 * mad), 1.0)

        return jnp.clip(-2.0 * slope, 0.0, 400.0), cutoff_shell / (grid_size * sr), has_fit

    cone_bfactors, cone_freq_caps, has_fits = jax.vmap(fit_cone)(cross_powers, fsc_curves)
    median_bfactor = jnp.nan_to_num(jnp.nanmedian(jnp.where(has_fits, cone_bfactors, jnp.nan)), nan=0.0)
    median_freq_cap = jnp.nan_to_num(jnp.nanmedian(jnp.where(has_fits, cone_freq_caps, jnp.nan)), nan=freq_inv_A[-1])

    # Unresolved cones inherit the median; cap outliers at cone edges to keep E_raw well-behaved
    cone_bfactors = jnp.where(has_fits, jnp.clip(cone_bfactors, 0.0, jnp.maximum(2.0 * median_bfactor, 250.0)), median_bfactor)
    cone_freq_caps = jnp.where(has_fits, cone_freq_caps, median_freq_cap)

    capped_freq = jnp.minimum(freq_inv_A[None, :], cone_freq_caps[:, None])
    envelopes = jnp.exp(-0.25 * cone_bfactors[:, None] * (capped_freq ** 2)).at[:, 0].set(1.0)
    return envelopes, cone_bfactors


@partial(jax.jit, static_argnames=("grid_size", "hard_cones"))
def _scatter_directional_curves(curves, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones=False):
    """Cone-weighted angular interpolation of per-direction 1D curves back onto the 3D rfft grid."""
    freq_z, freq_y, freq_x = _rfft_freq_grids(grid_size)
    radius = jnp.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2)
    safe_radius = jnp.where(radius > 0, radius, 1.0)
    grid_shape = (grid_size, grid_size, grid_size // 2 + 1)

    def accumulate_cone(carry, item):
        weighted_sum, total_weight = carry
        direction, curve = item
        cos_angle = jnp.clip(jnp.abs(freq_z * direction[0] + freq_y * direction[1] + freq_x * direction[2]) / safe_radius, 0.0, 1.0)
        cone_w = jnp.where(radius > 0, _cone_weight(cos_angle, cone_cos, cone_sigma, hard_cones), 1.0)

        padded_curve = jnp.append(curve, curve[-1])
        shell_values = jnp.take(padded_curve, shell_idx)
        return (weighted_sum + cone_w * shell_values, total_weight + cone_w), None

    init = (jnp.zeros(grid_shape, jnp.float32), jnp.zeros(grid_shape, jnp.float32))
    (weighted_sum, total_weight), _ = jax.lax.scan(accumulate_cone, init, (dirs, curves))
    return weighted_sum / jnp.maximum(total_weight, 1e-8)


def _smooth_radial_curves(curves):
    """Radial [0.25, 0.5, 0.25] smoothing to suppress Monte Carlo variance in narrow cones."""
    kernel = jnp.array([0.25, 0.5, 0.25], dtype=jnp.float32)
    smooth_1d = lambda curve: jnp.convolve(jnp.pad(curve, (1, 1), mode="edge"), kernel, mode="valid")
    return jax.vmap(smooth_1d)(curves) if curves.ndim == 2 else smooth_1d(curves)


def _phase_randomized_map(volume, shell_idx, start_shell, key):
    """Replace Fourier phases beyond `start_shell` with random phases, preserving amplitudes."""
    ft = jnp.fft.rfftn(volume)
    noise_ft = jnp.fft.rfftn(jax.random.normal(key, volume.shape))
    randomized = jnp.abs(ft) * jnp.exp(1j * jnp.angle(noise_ft))
    ft = jnp.where(shell_idx >= start_shell, randomized, ft)
    return jnp.fft.irfftn(ft, s=volume.shape)


def fsc_resolution(curve, sr, grid_size, threshold=0.143):
    """Resolution (A) at which an FSC curve first crosses `threshold`."""
    curve = np.asarray(curve)
    below = np.nonzero(curve < threshold)[0]
    below = below[below > 0]
    if below.size == 0:
        return float(grid_size * sr / (len(curve) - 1))

    idx = int(below[0])
    prev_val, curr_val = curve[idx - 1], curve[idx]
    frac = 0.0 if prev_val == curr_val else (prev_val - threshold) / (prev_val - curr_val)
    shell = (idx - 1) + float(np.clip(frac, 0.0, 1.0))
    return np.inf if shell <= 0.0 else float(grid_size * sr / shell)


def guinier_envelope(grid_size, sr, b_factor, resolution):
    """Isotropic blur envelope exp(-B s^2 / 4) on the rfft grid, capped beyond `resolution`."""
    freq_z, freq_y, freq_x = (np.asarray(f) for f in _rfft_freq_grids(grid_size))
    freq_inv_A = np.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2) / sr
    freq_inv_A = np.minimum(freq_inv_A, 1.0 / max(resolution, 2.0 * sr))
    return np.exp(-0.25 * b_factor * (freq_inv_A ** 2)).astype(np.float32)


def fsc_noise_floor(fsc_3d, sr=None, resolution=None):
    """Residual high-frequency FSC floor strictly above global resolution, clipped to 0.04-0.25."""
    fsc_3d = np.asarray(fsc_3d)
    freq_z, freq_y, freq_x = (np.asarray(f) for f in _rfft_freq_grids(fsc_3d.shape[0]))
    freq_rad = np.broadcast_to(np.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2), fsc_3d.shape)
    min_freq = 0.45
    if sr is not None and resolution is not None and np.isfinite(resolution) and resolution > 0.0:
        min_freq = max(min_freq, 1.15 * float(sr) / float(resolution))
    tail = fsc_3d[(freq_rad >= min_freq) & (freq_rad <= 0.50)]
    if tail.size < 32:
        return 0.04
    return float(np.clip(np.percentile(tail, 90.0), 0.04, 0.25))


def save_fourier_3dfsc(fourier_weight, output_path="3dfsc.mrc"):
    """Expand an rfftn half-spectrum to the full cube via Hermitian symmetry and save it centered."""
    print(f"{bcolors.OKBLUE}Saving Centered 3D-FSC Spectrum...{bcolors.ENDC}")
    half = np.asarray(fourier_weight, dtype=np.float32)
    n = half.shape[0]
    neg_idx = (-np.arange(n)) % n
    kx_src = n - np.arange(n // 2 + 1, n)
    full = np.concatenate([half, half[np.ix_(neg_idx, neg_idx, kx_src)]], axis=2)
    ImageHandler().write(np.fft.fftshift(full).astype(np.float32), output_path, overwrite=True)


def _compute_missing_cone_geometry(grid_size, sr, shell_np, flat_shell, mult_np, gate, taper_1d,
                                   best_res_A, detect_low_res_A=10.0, wilson_res_A=4.5):
    """Detect missing-cone axis and precompute null-space masks (anisotropy-agnostic DM + d <= 4.5 A Wilson band)."""
    n_shells = grid_size // 2 + 1
    shells = np.arange(n_shells)
    shell_sum = lambda arr: np.bincount(flat_shell, weights=arr.ravel(), minlength=n_shells + 1)[:n_shells]

    freq_z = np.fft.fftfreq(grid_size)[:, None, None]
    freq_y = np.fft.fftfreq(grid_size)[None, :, None]
    freq_x = np.fft.rfftfreq(grid_size)[None, None, :]
    freq_rad = np.sqrt(freq_z ** 2 + freq_y ** 2 + freq_x ** 2)
    safe_rad = np.where(freq_rad > 0.0, freq_rad, 1.0)
    unit_k = (freq_z / safe_rad, freq_y / safe_rad, freq_x / safe_rad)

    # 1. Missing-cone axis detection over medium-to-high frequencies (<= 10 A up to best_res_A)
    detect_low_shell = max(3, int(round((grid_size * sr) / float(detect_low_res_A))))
    detect_bp_1d = _cosine_ramp(shells, detect_low_shell - 1.0, detect_low_shell + 1.0) * taper_1d
    detect_bp_3d = np.append(detect_bp_1d, 0.0)[shell_np]

    missing_detect_w = mult_np * (1.0 - gate) * detect_bp_3d
    missing_fraction = float(np.sum(missing_detect_w) / max(np.sum(mult_np * detect_bp_3d), 1.0))

    cov = np.zeros((3, 3), dtype=np.float64)
    cov_norm = max(float(np.sum(missing_detect_w)), 1e-12)
    for row in range(3):
        for col in range(row, 3):
            cov[row, col] = cov[col, row] = float(np.sum(missing_detect_w * unit_k[row] * unit_k[col])) / cov_norm
    _, eigvecs = np.linalg.eigh(cov)
    missing_axis_zyx, ref_axis_1_zyx, ref_axis_2_zyx = eigvecs[:, 2], eigvecs[:, 1], eigvecs[:, 0]

    def _mean_gate_along(axis):
        cone = np.abs(unit_k[0] * axis[0] + unit_k[1] * axis[1] + unit_k[2] * axis[2]) >= 0.85
        axis_w = mult_np * detect_bp_3d * cone
        return float(np.sum(axis_w * gate) / max(np.sum(axis_w), 1e-12))

    gate_missing = _mean_gate_along(missing_axis_zyx)
    gate_ref_1 = _mean_gate_along(ref_axis_1_zyx)
    gate_ref_2 = _mean_gate_along(ref_axis_2_zyx)
    gate_ref = 0.5 * (gate_ref_1 + gate_ref_2) if gate_ref_1 >= 0.75 * gate_ref_2 else gate_ref_2

    is_active = bool((missing_fraction >= 0.05) and (gate_ref_2 > 0.25) and (gate_missing < 0.75 * gate_ref_2))

    # 2. Wilson-regime Fourier amplitude isotropy band: strictly d <= 4.5 A (zero secondary-structure anisotropy)
    wilson_res_A = float(wilson_res_A)
    wilson_low_shell = max(3, int(round((grid_size * sr) / wilson_res_A)))
    wilson_bp_1d = _cosine_ramp(shells, wilson_low_shell - 1.0, wilson_low_shell + 1.0) * taper_1d
    wilson_bp_3d = np.append(wilson_bp_1d, 0.0)[shell_np]

    measured_weights = mult_np * gate * wilson_bp_3d
    missing_weights = mult_np * (1.0 - gate) * wilson_bp_3d
    measured_count = shell_sum(measured_weights)
    missing_count = shell_sum(missing_weights)
    valid_shells = ((measured_count >= 16.0) & (missing_count >= 16.0)).astype(np.float32)

    wilson_active = bool(is_active and (best_res_A < wilson_res_A) and (np.sum(valid_shells) >= 2))
    active_mask = (wilson_bp_3d > 0.0) & (np.append(valid_shells, 0.0)[shell_np] > 0.0)
    active_idx = np.flatnonzero(active_mask.ravel()).astype(np.int32)

    return {
        "active": is_active,
        "wilson_active": wilson_active,
        "wilson_res_A": wilson_res_A,
        "missing_fraction": missing_fraction,
        "gate_missing": gate_missing,
        "gate_ref": gate_ref,
        "missing_axis_zyx": missing_axis_zyx.astype(np.float32),
        "gate": jnp.asarray(gate, dtype=jnp.float32),
        "taper": jnp.asarray(np.append(taper_1d, 0.0)[shell_np], dtype=jnp.float32),
        "active_idx": jnp.asarray(active_idx, dtype=jnp.int32),
        "active_shell": jnp.asarray(flat_shell[active_idx], dtype=jnp.int32),
        "measured_weights": jnp.asarray(measured_weights.ravel()[active_idx], dtype=jnp.float32),
        "missing_weights": jnp.asarray(missing_weights.ravel()[active_idx], dtype=jnp.float32),
        "measured_count": jnp.asarray(measured_count, dtype=jnp.float32),
        "missing_count": jnp.asarray(missing_count, dtype=jnp.float32),
        "valid_shells": jnp.asarray(valid_shells, dtype=jnp.float32),
        "n_valid_shells": jnp.float32(max(float(np.sum(valid_shells)), 1.0)),
        "n_shells": int(n_shells),
    }


def _compute_deconv_weights(ft1, ft2, wiener_c2_3d, fsc_spherical, shell_idx, mult, sr,
                            envelope_3d=None, bfactor=None, low_res=10.0,
                            power_boost=1.0, max_gain=None, output_gain=0.0, oob_wall=0.1):
    """3D directional deconvolution operators (forward_weight, target_weight, gain_fit/gain_out) and missing-cone plan."""
    grid_size = ft1.shape[0]
    n_shells = grid_size // 2 + 1
    shell_np = np.asarray(shell_idx, dtype=np.int32)
    flat_shell = shell_np.ravel()
    mult_np = np.asarray(mult, dtype=np.float64)
    shell_sum = lambda arr: np.bincount(flat_shell, weights=arr.ravel(), minlength=n_shells + 1)[:n_shells]

    shells = np.arange(n_shells)
    freq_inv_A = shells / (grid_size * sr)

    # 1. Global (FSC=0.143) and best-direction (at least 10% of shell with C >= 0.5) resolution shells
    confidence_sq = np.clip(np.asarray(wiener_c2_3d, dtype=np.float64), 0.0, 1.0)
    confidence = np.sqrt(confidence_sq)

    below_global = np.nonzero((shells >= 3) & (np.asarray(fsc_spherical) < 0.143))[0]
    global_shell = max(int(below_global[0]) - 1, 3) if below_global.size else n_shells - 1

    resolved_w = mult_np * (confidence >= 0.5)
    resolved_count = shell_sum(resolved_w)
    resolved_frac = resolved_count / np.maximum(shell_sum(mult_np), 1.0)
    below_best = np.nonzero((shells >= 3) & (resolved_frac < 0.10))[0]
    best_shell = max(int(below_best[0]) - 1 if below_best.size else n_shells - 1, global_shell)

    # Tail shell (C >= 0.35 <=> FSC_nf >= 0.065): preserves weak coherent XY phases for 0.143 map-to-model
    tail_frac = shell_sum(mult_np * (confidence >= 0.35)) / np.maximum(shell_sum(mult_np), 1.0)
    below_tail = np.nonzero((shells >= 3) & (tail_frac < 0.10))[0]
    tail_shell = max(int(below_tail[0]) - 1 if below_tail.size else n_shells - 1, best_shell)

    res_A = float(grid_size * sr / global_shell)
    best_res_A = float(grid_size * sr / best_shell)
    tail_res_A = float(grid_size * sr / tail_shell)

    guinier_lo_A = float(low_res) if low_res is not None else min(max(2.0 * best_res_A, 6.0), (grid_size * sr) / 3.0)

    # 2. Uncapped directional blur envelope E_raw (or isotropic if bfactor is explicitly given)
    if bfactor is not None or envelope_3d is None:
        b_fixed = 0.0 if bfactor is None else float(bfactor)
        capped_freq = np.minimum(freq_inv_A, freq_inv_A[best_shell])
        env_1d = np.exp(-0.25 * b_fixed * (capped_freq ** 2))
        envelope_raw = np.append(env_1d, env_1d[-1])[shell_np]
    else:
        envelope_raw = np.clip(np.asarray(envelope_3d, dtype=np.float64), 0.0, 1.0)
    envelope_raw[0, 0, 0] = 1.0

    # 3. Directional missing-cone gate and radial resolution taper
    gate = _cosine_ramp(confidence, 0.25, 0.5)
    taper_1d = 1.0 - _cosine_ramp(shells, tail_shell, tail_shell + max(2, int(round(0.1 * tail_shell))))
    taper = np.append(taper_1d, 0.0)[shell_np]
    taper_mc_1d = 1.0 - _cosine_ramp(shells, best_shell, best_shell + max(2, int(round(0.1 * best_shell))))

    # 4. Fit-gain cap on 1/E: automatic from 1/E at the shell where MMSE Wiener gain (C^2 / E) peaks
    inv_env = 1.0 / np.maximum(envelope_raw, 1e-12)
    denom_res = np.maximum(resolved_count, 1e-12)
    mmse_gain_shell = shell_sum(resolved_w * confidence_sq * inv_env) / denom_res
    inv_env_shell = shell_sum(resolved_w * inv_env) / denom_res

    valid_shells = (shells >= 1) & (shells <= best_shell) & (resolved_count > 0)
    peak_shell = int(np.argmax(np.where(valid_shells, mmse_gain_shell, -np.inf))) if np.any(valid_shells) else 1

    fit_gain_auto = max_gain is None or max_gain <= 0
    fit_max_gain = float(max(1.0, inv_env_shell[peak_shell])) if fit_gain_auto else float(max_gain)
    envelope_fit = (envelope_raw ** 4 + fit_max_gain ** -4.0) ** 0.25 if fit_max_gain > 1.0 else envelope_raw.copy()
    envelope_fit[0, 0, 0] = 1.0

    # 5. Effective deconvolution gain and optional output-gain decoupling (F = E_out / E_fit <= 1)
    alpha = float(np.clip(power_boost, 0.0, 1.5))
    confidence_exp = 2.0 - alpha
    boost = np.maximum(confidence, 0.5) ** (-alpha)
    gain_fit = (gate * confidence_sq * boost / np.maximum(envelope_fit, 1e-12)) * taper
    gain_fit[0, 0, 0] = 1.0

    target_max_gain = 1e6 if output_gain <= 0 else float(output_gain)
    if fit_max_gain > 1.0 and target_max_gain > fit_max_gain:
        envelope_out = (envelope_raw ** 4 + target_max_gain ** -4.0) ** 0.25
        output_ratio = envelope_out / np.maximum(envelope_fit, 1e-12)
        output_ratio[0, 0, 0] = 1.0
    else:
        output_ratio = np.ones_like(envelope_fit)

    gain_out = gain_fit / np.maximum(output_ratio, 1e-12)
    gain_out[0, 0, 0] = 1.0

    # Forward/target pair: F acts only in-band so the out-of-band Tikhonov wall stays unattenuated
    inband_weight = confidence * np.sqrt(gate) * taper
    forward_weight = inband_weight * output_ratio + float(oob_wall) * (1.0 - taper)
    target_weight = inband_weight * gain_fit
    forward_weight[0, 0, 0] = target_weight[0, 0, 0] = 1.0

    # 6. Diagnostic band SNR on the weighted target
    low_shell = max(3, int(round((grid_size * sr) / guinier_lo_A)))
    mean_power = 0.25 * (
        (np.asarray(ft1.real, np.float64) + np.asarray(ft2.real, np.float64)) ** 2
        + (np.asarray(ft1.imag, np.float64) + np.asarray(ft2.imag, np.float64)) ** 2
    )
    in_band = (shell_np >= low_shell) & (shell_np <= best_shell)
    weighted_power = mult_np * (target_weight ** 2) * mean_power
    band_snr = float(
        np.sum(weighted_power[in_band] * confidence_sq[in_band])
        / max(np.sum(weighted_power[in_band] * (1.0 - confidence_sq[in_band])), 1e-30)
    )

    # 7. Missing-cone null-space geometry (auto-disabled on isotropic maps)
    missing_cone = _compute_missing_cone_geometry(
        grid_size, sr, shell_np, flat_shell, mult_np, gate, taper_mc_1d, best_res_A,
        detect_low_res_A=guinier_lo_A, wilson_res_A=4.5,
    )

    return {
        "forward_weight": jnp.asarray(forward_weight, dtype=jnp.float32),
        "target_weight": jnp.asarray(target_weight, dtype=jnp.float32),
        "gain_fit": jnp.asarray(gain_fit, dtype=jnp.float32),
        "gain_out": jnp.asarray(gain_out, dtype=jnp.float32),
        "envelope_raw": envelope_raw.astype(np.float32),
        "taper_3d": jnp.asarray(taper, dtype=jnp.float32),
        "output_ratio_min": float(np.min(output_ratio)),
        "missing_cone": missing_cone,
        "res_A": res_A,
        "best_res_A": best_res_A,
        "guinier_lo_A": guinier_lo_A,
        "power_exp": confidence_exp,
        "fit_gain_used": fit_max_gain,
        "fit_gain_auto": fit_gain_auto,
        "fit_gain_res_A": float(grid_size * sr / peak_shell),
        "output_gain": float(output_gain),
        "band_snr": band_snr,
    }


def compute_fsc_weight(half1, half2, mask=None, mode="fsc_ref", directional=True,
                       n_cones=100, cone_angle=20.0, phase_randomize=True,
                       randomize_from_fsc=0.8, seed=0, sr=1.0, hard_cones=False, verbose=True,
                       bfactor=None, max_gain=None, output_gain=0.0, low_res=10.0,
                       power_boost=1.0, oob_wall=0.1):
    """3D FSC-derived Fourier weight and diagnostic/deconvolution dictionary."""
    if isinstance(half1, str):
        half1 = ImageHandler(half1).getData()
    if isinstance(half2, str):
        half2 = ImageHandler(half2).getData()
    if isinstance(mask, str):
        mask = ImageHandler(mask).getData()

    half1 = jnp.asarray(np.squeeze(np.asarray(half1)), dtype=jnp.float32)
    half2 = jnp.asarray(np.squeeze(np.asarray(half2)), dtype=jnp.float32)
    if half1.shape != half2.shape:
        raise ValueError(f"Half-map shapes differ: {half1.shape} vs {half2.shape}")
    grid_size = half1.shape[0]

    shell_idx, n_shells = _shell_index(grid_size)
    mult = hermitian_multiplicity(grid_size)

    if mode == "ones":
        return jnp.ones((grid_size, grid_size, grid_size // 2 + 1), jnp.float32), {"resolution": np.inf}

    ft1_raw, ft2_raw = jnp.fft.rfftn(half1), jnp.fft.rfftn(half2)
    fsc_unmasked = _shell_fsc(ft1_raw, ft2_raw, shell_idx, mult, n_shells)

    if mask is not None:
        mask_j = jnp.asarray(np.squeeze(np.asarray(mask)), dtype=jnp.float32)
        masked1, masked2 = half1 * mask_j, half2 * mask_j
    else:
        masked1, masked2 = half1, half2

    ft1, ft2 = jnp.fft.rfftn(masked1), jnp.fft.rfftn(masked2)
    fsc_masked = _shell_fsc(ft1, ft2, shell_idx, mult, n_shells)
    cross_power_spherical = _shell_crosspower(ft1, ft2, shell_idx, mult, n_shells)

    cone_cos = float(np.cos(np.deg2rad(cone_angle)))
    cone_sigma = float(np.deg2rad(cone_angle) / 2.0)
    dirs = _fibonacci_half_sphere(n_cones) if directional else _fibonacci_half_sphere(1)

    start_shell = n_shells
    if mask is not None and phase_randomize:
        below = np.nonzero(np.asarray(fsc_unmasked) < randomize_from_fsc)[0]
        below = below[below > 0]
        if below.size > 0:
            start_shell = int(below[0])
            key1, key2 = jax.random.split(jax.random.PRNGKey(seed))
            rand1 = _phase_randomized_map(half1, shell_idx, start_shell, key1)
            rand2 = _phase_randomized_map(half2, shell_idx, start_shell, key2)
            ft1_rand, ft2_rand = jnp.fft.rfftn(rand1 * mask_j), jnp.fft.rfftn(rand2 * mask_j)

            if directional:
                fsc_rand, cross_power_rand = _directional_shell_fsc(
                    ft1_rand, ft2_rand, dirs, shell_idx, mult, n_shells, grid_size, cone_cos, cone_sigma, hard_cones
                )
            else:
                fsc_rand = _shell_fsc(ft1_rand, ft2_rand, shell_idx, mult, n_shells)
                cross_power_rand = _shell_crosspower(ft1_rand, ft2_rand, shell_idx, mult, n_shells)
            fsc_rand = _smooth_radial_curves(fsc_rand)
            cross_power_rand = _smooth_radial_curves(cross_power_rand)
        else:
            fsc_rand = jnp.zeros((n_cones, n_shells) if directional else n_shells, jnp.float32)
            cross_power_rand = jnp.zeros_like(fsc_rand)
    else:
        fsc_rand = jnp.zeros((n_cones, n_shells) if directional else n_shells, jnp.float32)
        cross_power_rand = jnp.zeros_like(fsc_rand)

    shells = jnp.arange(n_shells)
    correct_from = start_shell + 2

    def _undo_mask_correlation(curve, rand_curve):
        corrected = (curve - rand_curve) / jnp.maximum(1.0 - rand_curve, 1e-3)
        corrected = jnp.where(shells >= correct_from, corrected, curve)
        return corrected, jnp.clip(corrected, 0.0, 0.999)

    if directional:
        raw_curves, cross_power_curves = _directional_shell_fsc(
            ft1, ft2, dirs, shell_idx, mult, n_shells, grid_size, cone_cos, cone_sigma, hard_cones
        )
        fsc_corrected_dir, curves_clipped = jax.vmap(_undo_mask_correlation)(raw_curves, fsc_rand)
        fsc_corrected_spherical, _ = _undo_mask_correlation(
            fsc_masked, jnp.mean(fsc_rand, axis=0) if fsc_rand.ndim == 2 else fsc_rand
        )
    else:
        fsc_corrected_spherical, curves_clipped = _undo_mask_correlation(fsc_masked, fsc_rand)
        curves_clipped = curves_clipped[None, :]
        cross_power_curves = cross_power_spherical[None, :]

    cross_power_curves = jnp.where(
        shells >= correct_from, cross_power_curves - jnp.atleast_2d(cross_power_rand), cross_power_curves
    )

    curves_fsc = curves_clipped.at[:, 0].set(1.0)
    curves_wiener = (2.0 * curves_clipped / (1.0 + curves_clipped)).at[:, 0].set(1.0)
    curves_env, cone_bfactors = _fit_guinier_envelope(
        cross_power_curves, curves_clipped, n_shells, grid_size, sr, low_res=low_res
    )

    mode_curves = {
        "fsc_ref": jnp.sqrt(curves_wiener),
        "wiener": curves_wiener,
        "envelope": curves_env,
        "guinier_wiener": curves_env * curves_wiener,
        "fsc": curves_fsc,
        "wiener_deconv": curves_fsc,
        "wiener_denoising": curves_fsc,
    }
    if mode not in mode_curves:
        raise ValueError(f"Unknown FSC weighting mode: {mode}")
    curves_selected = mode_curves[mode].at[:, 0].set(1.0)

    def _scatter_to_3d(curves):
        vol = (
            _scatter_directional_curves(curves, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones)
            if directional else curves[0][shell_idx]
        )
        return jnp.clip(vol, 0.0, 1.0)

    skip_extra_scatter = mode in ("wiener_deconv", "wiener_denoising")
    weight = None if skip_extra_scatter else _scatter_to_3d(curves_selected)
    snr_weight = weight if mode == "wiener" else (None if skip_extra_scatter else _scatter_to_3d(curves_wiener))

    if directional:
        signed_curves = jnp.clip(fsc_corrected_dir, -1.0, 0.999).at[:, 0].set(1.0)
        fsc_3d = np.clip(np.asarray(
            _scatter_directional_curves(signed_curves, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones)
        ), 0.0, 1.0)
    else:
        signed_curves = jnp.clip(fsc_corrected_spherical, -1.0, 0.999).at[0].set(1.0)
        fsc_3d = np.clip(np.asarray(signed_curves[shell_idx]), 0.0, 1.0)

    resolution = fsc_resolution(fsc_corrected_spherical, sr, grid_size)
    noise_floor = fsc_noise_floor(fsc_3d, sr=sr, resolution=resolution)
    floor_hi = min(max(1.5 * noise_floor, 0.06), 0.13)
    fsc_denoised = fsc_3d * _cosine_ramp(fsc_3d, 0.4 * floor_hi, floor_hi)
    wiener_c2 = (2.0 * fsc_denoised / (1.0 + fsc_denoised)).astype(np.float32)

    b_iso = float(np.median(np.asarray(cone_bfactors))) if bfactor is None else float(bfactor)
    envelope_iso = guinier_envelope(grid_size, sr, b_iso, resolution)
    if max_gain is not None and max_gain > 0:
        envelope_iso = np.maximum(envelope_iso, 1.0 / float(max_gain))

    envelope_3d = _scatter_to_3d(curves_env)
    deconv = _compute_deconv_weights(
        ft1, ft2, wiener_c2, fsc_corrected_spherical, shell_idx, mult, sr,
        envelope_3d=envelope_3d, bfactor=bfactor, low_res=low_res,
        power_boost=power_boost, max_gain=max_gain, output_gain=output_gain, oob_wall=oob_wall,
    )

    if mode == "wiener_deconv":
        weight = deconv["gain_fit"]
    elif mode == "wiener_denoising":
        weight = jnp.asarray(wiener_c2)

    info = {
        "fsc_unmasked": np.asarray(fsc_unmasked),
        "fsc_masked": np.asarray(fsc_masked),
        "fsc_random": np.asarray(fsc_rand),
        "fsc_corrected": np.asarray(fsc_corrected_spherical),
        "resolution": resolution,
        "randomization_shell": start_shell,
        "n_shells": n_shells,
        "b_factors": np.asarray(cone_bfactors),
        "snr_weight": snr_weight,
        "noise_floor": noise_floor,
        "wiener_c2": wiener_c2,
        "envelope": envelope_iso,
        "b_iso": b_iso,
        **deconv,
    }
    if directional:
        info["fsc_directional"] = np.asarray(fsc_corrected_dir)
        info["directions"] = np.asarray(dirs)

    if verbose:
        gain_src = (f"auto 1/E at {deconv['fit_gain_res_A']:.2f} A" if deconv["fit_gain_auto"] else "given")
        out_label = "no cap" if output_gain <= 0 else f"{output_gain:.0f}x"
        print(f"{bcolors.OKCYAN}###### 3D FSC confidence map ######{bcolors.ENDC}")
        print(f"  box {grid_size}^3 @ {sr:.3f} A/px | "
              f"{'directional (' + str(n_cones) + ' cones, ' + str(cone_angle) + ' deg)' if directional else 'spherical'}")
        if mask is not None and phase_randomize and start_shell < n_shells:
            print(f"  phase randomization from shell {start_shell} "
                  f"({grid_size * sr / max(start_shell, 1):.2f} A) to undo mask correlation")
        print(f"  FSC = 0.143 at {resolution:.2f} A (best dir {deconv['best_res_A']:.2f} A) | noise floor {noise_floor:.3f}")
        print(f"  3D Wiener: Guinier [{deconv['guinier_lo_A']:.1f}-{deconv['best_res_A']:.1f} A] "
              f"B_iso {b_iso:.1f} A^2 ({'fixed' if bfactor is not None else 'median cones'}) | "
              f"Fit gain {deconv['fit_gain_used']:.1f}x ({gain_src}) -> Output gain {out_label} "
              f"(F min {deconv['output_ratio_min']:.3f}) | "
              f"Max G_fit {float(deconv['gain_fit'].max()):.1f}x (C^{deconv['power_exp']:.1f}/E) | "
              f"Band SNR {deconv['band_snr']:.2f}")

    return weight, info