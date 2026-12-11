import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from xmipp_metadata.image_handler import ImageHandler
from hax.utils import *


def _rfft_freq_grids(grid_size, as_jax=True):
    """Broadcastable (freq_z, freq_y, freq_x) in cycles/voxel matching rfftn axis order."""
    mod = jnp if as_jax else np
    return (
        mod.fft.fftfreq(grid_size)[:, None, None],
        mod.fft.fftfreq(grid_size)[None, :, None],
        mod.fft.rfftfreq(grid_size)[None, None, :],
    )


def _rfft_unit_dirs(grid_size, as_jax=True):
    mod = jnp if as_jax else np
    fz, fy, fx = _rfft_freq_grids(grid_size, as_jax=as_jax)
    rad = mod.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
    safe = mod.where(rad > 0, rad, 1.0)
    return rad, (fz / safe, fy / safe, fx / safe)


def _shell_index(grid_size):
    """Integer Fourier-shell index of every rfft voxel (0..n_shells-1 inside Nyquist, n_shells in corners)."""
    rad, _ = _rfft_unit_dirs(grid_size, as_jax=True)
    n_shells = grid_size // 2 + 1
    shell_idx = jnp.where(rad * grid_size <= grid_size / 2.0, jnp.round(rad * grid_size), n_shells).astype(jnp.int32)
    return shell_idx, n_shells


def hermitian_multiplicity(grid_size):
    """Multiplicity (1 on kx=0 and Nyquist planes, 2 elsewhere) for Parseval-consistent rfftn sums."""
    mult = 2.0 * jnp.ones((1, 1, grid_size // 2 + 1), dtype=jnp.float32).at[0, 0, 0].set(1.0)
    if grid_size % 2 == 0:
        mult = mult.at[0, 0, -1].set(1.0)
    return jnp.broadcast_to(mult, (grid_size, grid_size, grid_size // 2 + 1))


def _discrete_gauss_ft_1d(n: int, var_px: float, rfft: bool = False) -> np.ndarray:
    """Exact DFT of a normalized 1D discrete Gaussian (strictly positive PSF, zero Nyquist ringing)."""
    t = np.fft.fftfreq(n) * n
    k = np.exp(-0.5 * (t ** 2) / float(var_px))
    k /= k.sum()
    return (np.fft.rfft(k) if rfft else np.fft.fft(k)).real.astype(np.float32)


def discrete_gauss_ft_3d(shape, var_px):
    """Real FFT of a normalized 3D discrete Gaussian kernel (strictly positive PSF, zero Nyquist ringing)."""
    d, h, w = (shape, shape, shape) if isinstance(shape, int) else shape

    def _ft1d(n, rfft=False):
        t = jnp.fft.fftfreq(n) * n
        k = jnp.exp(-0.5 * (t ** 2) / var_px)
        k = k / jnp.sum(k)
        return (jnp.fft.rfft(k) if rfft else jnp.fft.fft(k)).real

    return (_ft1d(d)[:, None, None] * _ft1d(h)[None, :, None] * _ft1d(w, True)[None, None, :]).astype(jnp.float32)


def _fibonacci_half_sphere(n_dirs):
    """Near-uniform unit directions on the upper hemisphere in (z, y, x) order."""
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    z = idx / n_dirs
    radial = np.sqrt(np.maximum(0.0, 1.0 - z ** 2))
    phi = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return jnp.asarray(np.stack([z, radial * np.cos(phi), radial * np.sin(phi)], axis=1), dtype=jnp.float32)


def _cosine_ramp(values, start, end):
    t = np.clip((values - start) / max(end - start, 1e-12), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


@partial(jax.jit, static_argnames=("n_shells",))
def _shell_stats(ft1, ft2, shell_idx, mult, n_shells):
    """Isotropic FSC and cross-power Re(F1 * F2*) per shell."""
    flat = shell_idx.ravel()
    ssum = lambda arr: jax.ops.segment_sum(arr.ravel(), flat, num_segments=n_shells + 1)[:n_shells]
    cross = ssum(mult * (ft1.real * ft2.real + ft1.imag * ft2.imag))
    p1 = ssum(mult * (ft1.real ** 2 + ft1.imag ** 2))
    p2 = ssum(mult * (ft2.real ** 2 + ft2.imag ** 2))
    return cross / jnp.sqrt(p1 * p2 + 1e-20), cross / jnp.maximum(ssum(mult), 1e-8)


def _shell_fsc(ft1, ft2, shell_idx, mult, n_shells):
    return _shell_stats(ft1, ft2, shell_idx, mult, n_shells)[0]


def _shell_crosspower(ft1, ft2, shell_idx, mult, n_shells):
    return _shell_stats(ft1, ft2, shell_idx, mult, n_shells)[1]


def _cone_weight(unit_k, rad, direction, cone_cos, cone_sigma, hard_cones):
    cos_a = jnp.clip(jnp.abs(unit_k[0] * direction[0] + unit_k[1] * direction[1] + unit_k[2] * direction[2]), 0.0, 1.0)
    inside = cos_a >= cone_cos
    w = inside.astype(jnp.float32) if hard_cones else jnp.exp(-0.5 * (jnp.arccos(cos_a) / cone_sigma) ** 2) * inside
    return jnp.where(rad > 0, w, 1.0)


@partial(jax.jit, static_argnames=("n_shells", "grid_size", "hard_cones"))
def _directional_shell_fsc(ft1, ft2, dirs, shell_idx, mult, n_shells, grid_size,
                           cone_cos, cone_sigma, hard_cones=False):
    """Per-cone FSC and cross-power curves -> (n_dirs, n_shells)."""
    rad, unit_k = _rfft_unit_dirs(grid_size, as_jax=True)
    cross_t = mult * (ft1.real * ft2.real + ft1.imag * ft2.imag)
    p1_t = mult * (ft1.real ** 2 + ft1.imag ** 2)
    p2_t = mult * (ft2.real ** 2 + ft2.imag ** 2)
    flat = shell_idx.ravel()

    def scan_cone(_, d):
        cw = _cone_weight(unit_k, rad, d, cone_cos, cone_sigma, hard_cones)
        ssum = lambda arr: jax.ops.segment_sum((cw * arr).ravel(), flat, num_segments=n_shells + 1)[:n_shells]
        csum, wsum = ssum(cross_t), ssum(cw * mult)
        fsc = jnp.where(wsum < 0.1, 1.0, csum / jnp.sqrt(ssum(p1_t) * ssum(p2_t) + 1e-20))
        return None, (fsc, csum / jnp.maximum(wsum, 1e-8))

    return jax.lax.scan(scan_cone, None, dirs)[1]


@partial(jax.jit, static_argnames=("n_shells", "grid_size"))
def _fit_guinier_envelope(cross_powers, fsc_curves, n_shells, grid_size, sr,
                          res_thresh=0.143, low_res=10.0, n_iter=6, dir_floor=0.25):
    """Empirical 3D anisotropic envelope E_total(d, s) = E_rad(s) * E_dir(d, s) from unbiased Re(F1 * F2*).
    Inverts both radial B-factor blur and non-Gaussian directional MAP damping inside the measured band."""
    shells = jnp.arange(n_shells)
    freq = shells / (grid_size * sr)
    freq_sq = freq ** 2
    min_s = jnp.maximum(3, jnp.ceil((grid_size * sr) / low_res).astype(jnp.int32))

    def fit_cone(cp, fsc):
        cut = jnp.maximum(jnp.min(jnp.where((fsc < res_thresh) & (shells >= 3), shells, n_shells)) - 1, min_s)
        valid = (shells >= min_s) & (shells <= cut) & (cp > 1e-12)
        log_p = jnp.log(jnp.maximum(cp, 1e-12))
        bw = w = valid.astype(jnp.float32)
        slope = jnp.float32(0.0)
        for _ in range(n_iter):
            ws = jnp.maximum(jnp.sum(w), 1e-8)
            mx, my = jnp.sum(w * freq_sq) / ws, jnp.sum(w * log_p) / ws
            slope = jnp.sum(w * (freq_sq - mx) * (log_p - my)) / jnp.maximum(jnp.sum(w * (freq_sq - mx) ** 2), 1e-12)
            res = jnp.abs(log_p - (slope * freq_sq + (my - slope * mx)))
            mad = jnp.maximum(1.4826 * jnp.nan_to_num(jnp.nanmedian(jnp.where(valid, res, jnp.nan)), nan=0.05), 0.05)
            w = bw / jnp.maximum(res / (1.345 * mad), 1.0)
        return jnp.clip(-2.0 * slope, 0.0, 400.0), cut, jnp.sum(valid) >= 4

    bf, cut_s, ok = jax.vmap(fit_cone)(cross_powers, fsc_curves)
    med_b = jnp.nan_to_num(jnp.nanmedian(jnp.where(ok, bf, jnp.nan)), nan=0.0)
    med_cut = jnp.rint(jnp.nan_to_num(jnp.nanmedian(jnp.where(ok, cut_s.astype(jnp.float32), jnp.nan)), nan=float(n_shells - 1))).astype(jnp.int32)
    bf = jnp.where(ok, jnp.clip(bf, 0.0, jnp.maximum(2.0 * med_b, 250.0)), med_b)
    cut_s = jnp.clip(jnp.where(ok, cut_s, med_cut), min_s, n_shells - 1)
    fcap = cut_s / (grid_size * sr)

    # Smooth unbiased cross-power radially to suppress per-shell variance
    k_sm = jnp.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=jnp.float32)
    cp_sm = jax.vmap(lambda c: jnp.convolve(jnp.pad(jnp.maximum(c, 0.0), (2, 2), mode="edge"), k_sm, mode="valid"))(cross_powers)

    # Best-measured directional reference power per shell (top cones by FSC)
    fsc_max = jnp.max(fsc_curves, axis=0, keepdims=True)
    is_ref = (fsc_curves >= jnp.maximum(0.85 * fsc_max, res_thresh)) & (cp_sm > 1e-12)
    cp_ref = jnp.nan_to_num(jnp.nanmedian(jnp.where(is_ref, cp_sm, jnp.nan), axis=0), nan=0.0)

    # Radial Guinier B-factor from the well-measured reference directions (avoids double-counting anisotropy)
    b_ref_raw, _, ok_ref = fit_cone(cp_ref, fsc_max[0])
    b_ref = jnp.where(ok_ref, b_ref_raw, med_b)
    env_rad = jnp.exp(-0.25 * b_ref * (jnp.minimum(freq[None, :], fcap[:, None]) ** 2))

    # Empirical directional attenuation E_dir(d, s) = sqrt(cp_d / cp_ref), ramped from 16 A -> 8 A & frozen at cut_s
    res_s = (grid_size * sr) / jnp.maximum(shells.astype(jnp.float32), 1.0)
    w_aniso = 0.5 * (1.0 - jnp.cos(jnp.pi * jnp.clip((16.0 - res_s) / 8.0, 0.0, 1.0)))
    raw_dir = jnp.where(cp_ref[None, :] > 1e-12, jnp.sqrt(cp_sm / jnp.maximum(cp_ref[None, :], 1e-12)), 1.0)
    e_dir_raw = jnp.clip(raw_dir, dir_floor, 1.0) ** w_aniso[None, :]
    e_dir_at_cut = jnp.take_along_axis(e_dir_raw, cut_s[:, None], axis=1)
    e_dir = jnp.where(shells[None, :] <= cut_s[:, None], e_dir_raw, e_dir_at_cut)

    env = (env_rad * e_dir).at[:, 0].set(1.0)
    return env, bf


@partial(jax.jit, static_argnames=("grid_size", "hard_cones"))
def _scatter_directional_curves(curves, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones=False):
    """Cone-weighted angular interpolation of per-direction 1D curves back onto the 3D rfft grid."""
    rad, unit_k = _rfft_unit_dirs(grid_size, as_jax=True)

    def acc(carry, item):
        wsum, tsum = carry
        d, curve = item
        cw = _cone_weight(unit_k, rad, d, cone_cos, cone_sigma, hard_cones)
        return (wsum + cw * jnp.take(jnp.append(curve, curve[-1]), shell_idx), tsum + cw), None

    z = jnp.zeros((grid_size, grid_size, grid_size // 2 + 1), jnp.float32)
    (wsum, tsum), _ = jax.lax.scan(acc, (z, z), (dirs, curves))
    return wsum / jnp.maximum(tsum, 1e-8)


def _smooth_radial_curves(curves):
    """Radial [0.25, 0.5, 0.25] smoothing to suppress Monte Carlo variance in narrow cones."""
    k = jnp.array([0.25, 0.5, 0.25], dtype=jnp.float32)
    f = lambda c: jnp.convolve(jnp.pad(c, (1, 1), mode="edge"), k, mode="valid")
    return jax.vmap(f)(curves) if curves.ndim == 2 else f(curves)


def _phase_randomized_map(volume, shell_idx, start_shell, key):
    """Replace Fourier phases beyond `start_shell` with random phases, preserving amplitudes."""
    ft = jnp.fft.rfftn(volume)
    nft = jnp.fft.rfftn(jax.random.normal(key, volume.shape))
    return jnp.fft.irfftn(
        jnp.where(shell_idx >= start_shell, jnp.abs(ft) * jnp.exp(1j * jnp.angle(nft)), ft), s=volume.shape
    )


def fsc_resolution(curve, sr, grid_size, threshold=0.143):
    """Resolution (A) at which an FSC curve first crosses `threshold`."""
    curve = np.asarray(curve)
    below = np.nonzero(curve < threshold)[0]
    below = below[below > 0]
    if below.size == 0:
        return float(grid_size * sr / (len(curve) - 1))
    idx = int(below[0])
    p, c = curve[idx - 1], curve[idx]
    shell = (idx - 1) + float(np.clip(0.0 if p == c else (p - threshold) / (p - c), 0.0, 1.0))
    return np.inf if shell <= 0.0 else float(grid_size * sr / shell)


def guinier_envelope(grid_size, sr, b_factor, resolution):
    """Isotropic blur envelope exp(-B s^2 / 4) on the rfft grid, capped beyond `resolution`."""
    rad, _ = _rfft_unit_dirs(grid_size, as_jax=False)
    freq = np.minimum(rad / sr, 1.0 / max(resolution, 2.0 * sr))
    return np.exp(-0.25 * b_factor * (freq ** 2)).astype(np.float32)


def fsc_noise_floor(fsc_3d, sr=None, resolution=None):
    """Residual high-frequency FSC floor strictly beyond global resolution, clipped to 0.04-0.25."""
    fsc_3d = np.asarray(fsc_3d)
    rad, _ = _rfft_unit_dirs(fsc_3d.shape[0], as_jax=False)
    rad = np.broadcast_to(rad, fsc_3d.shape)
    min_f = 0.45
    if sr is not None and resolution is not None and np.isfinite(resolution) and resolution > 0.0:
        min_f = max(min_f, 1.15 * float(sr) / float(resolution))
    tail = fsc_3d[(rad >= min_f) & (rad <= 0.50)]
    return 0.04 if tail.size < 32 else float(np.clip(np.percentile(tail, 90.0), 0.04, 0.25))


def save_fourier_3dfsc(fourier_weight, output_path="3dfsc.mrc"):
    """Expand an rfftn half-spectrum to the full cube via Hermitian symmetry and save it centered."""
    print(f"{bcolors.OKBLUE}Saving Centered 3D-FSC Spectrum...{bcolors.ENDC}")
    half = jnp.asarray(fourier_weight, dtype=jnp.float32)
    n = half.shape[0]
    neg = (-jnp.arange(n)) % n
    conj_half = half[neg][:, neg][:, :, n - jnp.arange(n // 2 + 1, n)]
    full = jnp.fft.fftshift(jnp.concatenate([half, conj_half], axis=2))
    ImageHandler().write(np.asarray(full, dtype=np.float32), output_path, overwrite=True)


@partial(jax.jit, static_argnames=("grid_size",))
def _analyze_anisotropy_gpu(grid_size, sr, shell_idx, mult, gate, taper_best_1d, low_res_A):
    shells = jnp.arange(grid_size // 2 + 1, dtype=jnp.float32)
    _, unit_k = _rfft_unit_dirs(grid_size, as_jax=True)

    det_lo = jnp.maximum(3.0, jnp.round((grid_size * sr) / low_res_A))
    ramp = 0.5 * (1.0 - jnp.cos(jnp.pi * jnp.clip((shells - (det_lo - 1.0)) / 2.0, 0.0, 1.0)))
    det_bp = jnp.append(ramp * taper_best_1d, 0.0)[shell_idx]

    miss_w = mult * (1.0 - gate) * det_bp
    miss_frac = jnp.sum(miss_w) / jnp.maximum(jnp.sum(mult * det_bp), 1.0)
    cov = jnp.array([[jnp.sum(miss_w * unit_k[r] * unit_k[c]) for c in range(3)] for r in range(3)])
    cov_norm = cov / jnp.maximum(jnp.trace(cov), 1e-12)
    _, eigvecs = jnp.linalg.eigh(cov_norm)
    ax_miss, ax_r1, ax_r2 = eigvecs[:, 2], eigvecs[:, 1], eigvecs[:, 0]

    def _mean_gate(ax):
        aw = mult * det_bp * (jnp.abs(unit_k[0] * ax[0] + unit_k[1] * ax[1] + unit_k[2] * ax[2]) >= 0.85)
        return jnp.sum(aw * gate) / jnp.maximum(jnp.sum(aw), 1e-12)

    return miss_frac, cov_norm, ax_miss, _mean_gate(ax_miss), _mean_gate(ax_r1), _mean_gate(ax_r2)


def _analyze_anisotropy(grid_size, sr, shell_idx, mult, gate, taper_best_1d, low_res_A=10.0):
    miss_frac, cov_norm, ax_miss, g_miss, g_r1, g_r2 = _analyze_anisotropy_gpu(
        grid_size, float(sr), jnp.asarray(shell_idx), jnp.asarray(mult, jnp.float32),
        jnp.asarray(gate, jnp.float32), jnp.asarray(taper_best_1d, jnp.float32), float(low_res_A),
    )
    miss_frac, g_miss, g_r1, g_r2 = float(miss_frac), float(g_miss), float(g_r1), float(g_r2)
    g_ref = 0.5 * (g_r1 + g_r2) if g_r1 >= 0.75 * g_r2 else g_r2
    is_active = bool((miss_frac >= 0.05) and (g_r2 > 0.25) and (g_miss < 0.75 * g_r2))
    return {
        "active": is_active, "missing_fraction": miss_frac,
        "gate_missing": g_miss, "gate_ref": g_ref,
        "missing_axis_zyx": np.asarray(ax_miss, dtype=np.float32),
        "cov_norm": np.asarray(cov_norm, dtype=np.float32),
    }


def compute_fsc_weight(half1, half2, mask=None, mode="fsc_ref", directional=True,
                       n_cones=100, cone_angle=20.0, phase_randomize=True,
                       randomize_from_fsc=0.8, seed=0, sr=1.0, hard_cones=False, verbose=True,
                       bfactor=None, max_gain=None, low_res=10.0, power_boost=1.0):
    """General 3D-FSC, Guinier envelope, directional anisotropy, and standard Fourier filter weights."""
    load = lambda x: ImageHandler(x).getData() if isinstance(x, str) else x
    half1 = jnp.asarray(np.squeeze(np.asarray(load(half1))), dtype=jnp.float32)
    half2 = jnp.asarray(np.squeeze(np.asarray(load(half2))), dtype=jnp.float32)
    if half1.shape != half2.shape:
        raise ValueError(f"Half-map shapes differ: {half1.shape} vs {half2.shape}")
    if half1.ndim != 3 or not (half1.shape[0] == half1.shape[1] == half1.shape[2]):
        raise ValueError(f"Expected cubic 3D volumes, got shape {half1.shape}")

    grid_size = half1.shape[0]
    shell_idx, n_shells = _shell_index(grid_size)
    mult = hermitian_multiplicity(grid_size)

    if mode == "ones":
        return jnp.ones((grid_size, grid_size, grid_size // 2 + 1), jnp.float32), {"resolution": np.inf}

    fsc_unmasked, _ = _shell_stats(jnp.fft.rfftn(half1), jnp.fft.rfftn(half2), shell_idx, mult, n_shells)
    mask_j = jnp.asarray(np.squeeze(np.asarray(load(mask))), dtype=jnp.float32) if mask is not None else None
    ft1 = jnp.fft.rfftn(half1 * mask_j if mask_j is not None else half1)
    ft2 = jnp.fft.rfftn(half2 * mask_j if mask_j is not None else half2)
    fsc_masked, cp_sph = _shell_stats(ft1, ft2, shell_idx, mult, n_shells)

    cone_cos, cone_sigma = float(np.cos(np.deg2rad(cone_angle))), float(np.deg2rad(cone_angle) / 2.0)
    dirs = _fibonacci_half_sphere(n_cones if directional else 1)

    start_shell = n_shells
    fsc_rand = jnp.zeros((n_cones, n_shells) if directional else n_shells, jnp.float32)
    cp_rand = jnp.zeros_like(fsc_rand)
    if mask_j is not None and phase_randomize:
        below = np.nonzero(np.asarray(fsc_unmasked) < randomize_from_fsc)[0]
        below = below[below > 0]
        if below.size > 0:
            start_shell = int(below[0])
            k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
            ft1_r = jnp.fft.rfftn(_phase_randomized_map(half1, shell_idx, start_shell, k1) * mask_j)
            ft2_r = jnp.fft.rfftn(_phase_randomized_map(half2, shell_idx, start_shell, k2) * mask_j)
            if directional:
                fsc_rand, cp_rand = _directional_shell_fsc(
                    ft1_r, ft2_r, dirs, shell_idx, mult, n_shells, grid_size, cone_cos, cone_sigma, hard_cones
                )
            else:
                fsc_rand, cp_rand = _shell_stats(ft1_r, ft2_r, shell_idx, mult, n_shells)
            fsc_rand, cp_rand = _smooth_radial_curves(fsc_rand), _smooth_radial_curves(cp_rand)

    shells_j = jnp.arange(n_shells)
    corr_from = start_shell + 2

    def _undo_mask_corr(c, rc):
        corr = jnp.where(shells_j >= corr_from, (c - rc) / jnp.maximum(1.0 - rc, 1e-3), c)
        return corr, jnp.clip(corr, 0.0, 0.999)

    if directional:
        raw_c, cp_c = _directional_shell_fsc(
            ft1, ft2, dirs, shell_idx, mult, n_shells, grid_size, cone_cos, cone_sigma, hard_cones
        )
        fsc_corr_dir, curves_clip = jax.vmap(_undo_mask_corr)(raw_c, fsc_rand)
        fsc_corr_sph, _ = _undo_mask_corr(fsc_masked, jnp.mean(fsc_rand, axis=0) if fsc_rand.ndim == 2 else fsc_rand)
    else:
        fsc_corr_sph, curves_clip = _undo_mask_corr(fsc_masked, fsc_rand)
        curves_clip, cp_c = curves_clip[None, :], cp_sph[None, :]

    cp_c = jnp.where(shells_j >= corr_from, cp_c - jnp.atleast_2d(cp_rand), cp_c)
    curves_fsc = curves_clip.at[:, 0].set(1.0)
    curves_wiener = (2.0 * curves_clip / (1.0 + curves_clip)).at[:, 0].set(1.0)
    curves_env, cone_bf = _fit_guinier_envelope(cp_c, curves_clip, n_shells, grid_size, sr, low_res=low_res)

    valid_modes = ("fsc_ref", "wiener", "envelope", "guinier_wiener", "fsc", "wiener_deconv", "wiener_denoising")
    if mode not in valid_modes:
        raise ValueError(f"Unknown FSC weighting mode: {mode}")

    scatter = lambda c: jnp.clip(
        _scatter_directional_curves(c, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones)
        if directional else c[0][shell_idx], 0.0, 1.0
    )

    if directional:
        fsc_3d = np.asarray(scatter(jnp.clip(fsc_corr_dir, -1.0, 0.999).at[:, 0].set(1.0)))
    else:
        fsc_3d = np.clip(np.asarray(jnp.clip(fsc_corr_sph, -1.0, 0.999).at[0].set(1.0)[shell_idx]), 0.0, 1.0)

    # Noise-floor-suppressed 3D consensus confidence C^2 = 2F / (1 + F)
    resolution = fsc_resolution(fsc_corr_sph, sr, grid_size)
    noise_floor = fsc_noise_floor(fsc_3d, sr=sr, resolution=resolution)
    floor_hi = min(max(1.5 * noise_floor, 0.06), 0.13)
    fsc_den = fsc_3d * _cosine_ramp(fsc_3d, 0.4 * floor_hi, floor_hi)
    wiener_c2 = (2.0 * fsc_den / (1.0 + fsc_den)).astype(np.float32)

    # General 3D spectral band & directional anisotropy
    shell_np = np.asarray(shell_idx, dtype=np.int32)
    flat_shell = shell_np.ravel()
    mult_np = np.asarray(mult, dtype=np.float64)
    ssum = lambda arr: np.bincount(flat_shell, weights=arr.ravel(), minlength=n_shells + 1)[:n_shells]
    shells = np.arange(n_shells)
    shell_mult = np.maximum(ssum(mult_np), 1.0)

    c2 = np.clip(wiener_c2.astype(np.float64), 0.0, 1.0)
    conf = np.sqrt(c2)
    below_g = np.nonzero((shells >= 3) & (np.asarray(fsc_corr_sph) < 0.143))[0]
    global_s = max(int(below_g[0]) - 1, 3) if below_g.size else n_shells - 1
    below_b = np.nonzero((shells >= 3) & ((ssum(mult_np * (conf >= 0.5)) / shell_mult) < 0.10))[0]
    best_s = max(int(below_b[0]) - 1 if below_b.size else n_shells - 1, global_s)
    below_t = np.nonzero((shells >= 3) & ((ssum(mult_np * (conf >= 0.35)) / shell_mult) < 0.10))[0]
    tail_s = max(int(below_t[0]) - 1 if below_t.size else n_shells - 1, best_s)

    res_A, best_res_A = float(grid_size * sr / global_s), float(grid_size * sr / best_s)
    low_res_A = float(low_res) if low_res is not None else min(max(2.0 * best_res_A, 6.0), (grid_size * sr) / 3.0)

    gate = _cosine_ramp(conf, 0.25, 0.5)
    taper_1d = 1.0 - _cosine_ramp(shells, tail_s, tail_s + max(2, int(round(0.1 * tail_s))))
    taper_3d = np.append(taper_1d, 0.0)[shell_np]
    taper_best_1d = 1.0 - _cosine_ramp(shells, best_s, best_s + max(2, int(round(0.1 * best_s))))

    anisotropy = (
        _analyze_anisotropy(grid_size, sr, shell_np, mult_np, gate, taper_best_1d, low_res_A=low_res_A)
        if directional else {
            "active": False, "missing_fraction": 0.0, "gate_missing": 1.0, "gate_ref": 1.0,
            "missing_axis_zyx": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "cov_norm": (np.eye(3, dtype=np.float32) / 3.0),
        }
    )

    b_iso = float(np.median(np.asarray(cone_bf))) if bfactor is None else float(bfactor)
    env_iso = guinier_envelope(grid_size, sr, b_iso, resolution)
    if max_gain is not None and max_gain > 0:
        env_iso = np.maximum(env_iso, 1.0 / float(max_gain))

    # Build 3D envelope and requested standard Fourier filter weight
    envelope_3d = None
    snr_weight = None
    if mode in ("envelope", "guinier_wiener", "wiener_deconv"):
        if bfactor is not None:
            freq_A = np.minimum(shells / (grid_size * sr), best_s / (grid_size * sr))
            env_1d = np.exp(-0.25 * float(bfactor) * (freq_A ** 2))
            envelope_3d = np.append(env_1d, env_1d[-1])[shell_np].astype(np.float32)
        else:
            envelope_3d = np.array(scatter(curves_env), dtype=np.float32, copy=True)
        envelope_3d[0, 0, 0] = 1.0

    if mode == "wiener_deconv":
        env_raw = np.clip(envelope_3d.astype(np.float64), 0.0, 1.0)
        cap = float(max_gain) if (max_gain is not None and max_gain > 0) else 1e6
        env_cap = (env_raw ** 4 + cap ** -4.0) ** 0.25 if cap > 1.0 else np.ones_like(env_raw)
        alpha = float(np.clip(power_boost, 0.0, 1.5))
        gain = (gate * c2 * (np.maximum(conf, 0.5) ** (-alpha)) * taper_3d) / np.maximum(env_cap, 1e-12)
        gain[0, 0, 0] = 1.0
        weight = jnp.asarray(gain, dtype=jnp.float32)
    elif mode == "wiener_denoising":
        weight = jnp.asarray(wiener_c2)
    else:
        mode_curves = {
            "fsc_ref": jnp.sqrt(curves_wiener), "wiener": curves_wiener,
            "envelope": curves_env, "guinier_wiener": curves_env * curves_wiener, "fsc": curves_fsc,
        }
        weight = scatter(mode_curves[mode].at[:, 0].set(1.0))
        snr_weight = weight if mode == "wiener" else scatter(curves_wiener)

    info = {
        "fsc_unmasked": np.asarray(fsc_unmasked), "fsc_masked": np.asarray(fsc_masked),
        "fsc_random": np.asarray(fsc_rand), "fsc_corrected": np.asarray(fsc_corr_sph),
        "resolution": resolution, "randomization_shell": start_shell, "n_shells": n_shells,
        "res_A": res_A, "best_res_A": best_res_A, "global_s": global_s, "best_s": best_s, "tail_s": tail_s,
        "low_res_A": low_res_A, "noise_floor": noise_floor, "fsc_3d": fsc_3d,
        "wiener_c2": wiener_c2, "gate": gate.astype(np.float32), "taper_3d": taper_3d.astype(np.float32),
        "taper_best_1d": taper_best_1d.astype(np.float32),
        "b_factors": np.asarray(cone_bf), "b_iso": b_iso, "envelope": env_iso,
        "envelope_3d": envelope_3d, "snr_weight": snr_weight, "anisotropy": anisotropy,
    }
    if directional:
        info["fsc_directional"], info["directions"] = np.asarray(fsc_corr_dir), np.asarray(dirs)

    if verbose:
        print(f"{bcolors.OKCYAN}###### 3D FSC confidence map ######{bcolors.ENDC}")
        print(f"  box {grid_size}^3 @ {sr:.3f} A/px | "
              f"{f'directional ({n_cones} cones, {cone_angle} deg)' if directional else 'spherical'} | mode={mode}")
        if mask_j is not None and phase_randomize and start_shell < n_shells:
            print(f"  phase randomization from shell {start_shell} "
                  f"({grid_size * sr / max(start_shell, 1):.2f} A) to undo mask correlation")
        print(f"  FSC = 0.143 at {resolution:.2f} A (best dir {best_res_A:.2f} A) | noise floor {noise_floor:.3f} | B_iso {b_iso:.1f} A^2")

    return weight, info

def plot_3dfsc_and_cone_fill(input_vol, output_vol, deconv, sr, output_png, mask=None):
    """3-row diagnostic: (1) 3D-FSC, 2D relative cone fill & sharpness ellipse;
    (2) Mollweide spheres of C^2 and relative output power; (3) real-space V_meas / V_null / V_final slices."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.gridspec import GridSpec
    from scipy.ndimage import map_coordinates

    n = input_vol.shape[0]
    sr = float(sr)
    axis = np.asarray(deconv["anisotropy"].get("missing_axis_zyx", [1.0, 0.0, 0.0]), dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    axis = axis / axis_norm if axis_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Fourier coordinates and Hermitian multiplicity
    fz = np.fft.fftfreq(n, sr)[:, None, None]
    fy = np.fft.fftfreq(n, sr)[None, :, None]
    fx = np.fft.rfftfreq(n, sr)[None, None, :]
    k_rad = np.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
    k_par = np.abs(fz * axis[0] + fy * axis[1] + fx * axis[2])
    k_perp = np.sqrt(np.maximum(k_rad ** 2 - k_par ** 2, 0.0))

    mult = np.full(k_rad.shape, 2.0, dtype=np.float64)
    mult[..., 0] = 1.0
    if n % 2 == 0:
        mult[..., -1] = 1.0

    c2 = np.clip(np.asarray(deconv["wiener_c2"], dtype=np.float64), 0.0, 1.0)
    gate = np.clip(np.asarray(deconv["gate"], dtype=np.float64), 0.0, 1.0)
    best_res_A = float(deconv["best_res_A"])
    low_res_A = float(deconv["mc_info"]["hinge_lo_A"]) if deconv.get("mc_info") else 10.0

    k_best = 1.0 / max(best_res_A, 2.0 * sr)
    k_lo = min(1.0 / max(low_res_A, 2.0 * sr), 0.5 * k_best)
    k_max = min(0.5 / sr, 1.15 * k_best)

    ft_in = np.fft.rfftn(np.asarray(input_vol, dtype=np.float32))
    ft_out = np.fft.rfftn(np.asarray(output_vol, dtype=np.float32))
    p_in = np.abs(ft_in).astype(np.float64) ** 2
    p_out = np.abs(ft_out).astype(np.float64) ** 2

    # Per-shell measured reference power P_meas(s) -> relative output power P_out(k) / P_meas(s)
    n_shells = n // 2 + 1
    shell = np.clip(np.rint(k_rad * n * sr).astype(np.int32), 0, n_shells - 1)
    flat_s = shell.ravel()
    wm_s = np.bincount(flat_s, weights=(mult * gate).ravel(), minlength=n_shells)
    pm_s = np.bincount(flat_s, weights=(mult * gate * p_out).ravel(), minlength=n_shells)
    p_meas_shell = np.where(wm_s >= 16.0, pm_s / np.maximum(wm_s, 1e-12), np.nan)
    rel_p_out = np.where(
        np.isfinite(p_meas_shell[shell]) & (k_rad <= k_best * 1.02),
        p_out / np.maximum(p_meas_shell[shell], 1e-12),
        np.nan,
    )

    # Overall missing-cone fill KPI inside [low_res_A, best_res_A]
    band_mask = (k_rad >= k_lo) & (k_rad <= k_best)
    kpi_valid = band_mask & np.isfinite(rel_p_out)
    w_miss_kpi = mult * (1.0 - gate) * kpi_valid
    cone_fill = float(np.sum(w_miss_kpi * np.where(kpi_valid, rel_p_out, 0.0)) / w_miss_kpi.sum()) if w_miss_kpi.sum() >= 32.0 else np.nan

    # --- Helper: NaN-safe 2D binning in (k_perp, k_par) ---
    edges = np.linspace(0.0, k_max, 65)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def bin2d(val):
        ok = np.isfinite(val)
        v_safe = np.where(ok, val, 0.0)
        w_safe = np.where(ok, mult, 0.0)
        num = np.histogram2d(k_par.ravel(), k_perp.ravel(), bins=(edges, edges), weights=(v_safe * w_safe).ravel())[0]
        den = np.histogram2d(k_par.ravel(), k_perp.ravel(), bins=(edges, edges), weights=w_safe.ravel())[0]
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    img_c2 = bin2d(c2)
    img_gate = bin2d(gate)
    img_rel = bin2d(rel_p_out)

    # --- Vis 4: Directional RMS gradient ratio sqrt(G_par / G_perp) via Parseval in [low_res_A, best_res_A] ---
    def sharpness_ratio(pwr):
        w_k = mult * band_mask * pwr
        g_par = float(np.sum(w_k * (k_par ** 2)))
        g_perp = 0.5 * float(np.sum(w_k * (k_perp ** 2)))
        return float(np.sqrt(g_par / max(g_perp, 1e-20)))

    rho_in = sharpness_ratio(p_in)
    rho_meas = sharpness_ratio(p_out * (gate ** 2))
    rho_out = sharpness_ratio(p_out)

    # --- Vis 2: Spherical Mollweide maps over [low_res_A, best_res_A] (with Friedel reflection) ---
    iz, iy, ix = np.nonzero(band_mask)
    kr = np.maximum(k_rad[iz, iy, ix], 1e-12)
    uz = fz.ravel()[iz] / kr
    uy = fy.ravel()[iy] / kr
    ux = fx.ravel()[ix] / kr
    w_half = 0.5 * mult[iz, iy, ix]

    uz_f = np.concatenate([uz, -uz])
    uy_f = np.concatenate([uy, -uy])
    ux_f = np.concatenate([ux, -ux])
    w_f = np.concatenate([w_half, w_half])
    lon = np.arctan2(uy_f, ux_f)
    lat = np.arcsin(np.clip(uz_f, -1.0, 1.0))

    lon_edges = np.linspace(-np.pi, np.pi, 61)
    lat_edges = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 31)

    def bin_sphere(val_1d):
        vf = np.concatenate([val_1d, val_1d])
        ok = np.isfinite(vf)
        v_safe = np.where(ok, vf, 0.0)
        w_safe = np.where(ok, w_f, 0.0)
        num = np.histogram2d(lat, lon, bins=(lat_edges, lon_edges), weights=v_safe * w_safe)[0]
        den = np.histogram2d(lat, lon, bins=(lat_edges, lon_edges), weights=w_safe)[0]
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    sph_c2 = bin_sphere(c2[iz, iy, ix])
    sph_rel = bin_sphere(rel_p_out[iz, iy, ix])

    # --- Vis 3: Real-space null-space decomposition sliced along missing_axis (vertical) ---
    v_final = np.asarray(output_vol, dtype=np.float32)
    v_meas = np.fft.irfftn(ft_out * gate, s=v_final.shape).astype(np.float32)
    v_null = (v_final - v_meas).astype(np.float32)

    inside_m = (np.asarray(mask) > 0) if (mask is not None and np.any(np.asarray(mask) > 0)) else (v_final > np.percentile(v_final, 95))
    coords_zyx = np.argwhere(inside_m)
    center_zyx = np.mean(coords_zyx, axis=0)

    # Pick horizontal slice axis e_perp1 along the widest molecular extent perpendicular to missing_axis
    rel_c = coords_zyx - center_zyx
    proj_perp = rel_c - np.outer(rel_c @ axis, axis)
    _, eigvecs = np.linalg.eigh(proj_perp.T @ proj_perp)
    e_perp1 = eigvecs[:, -1]
    e_perp1 = e_perp1 - (e_perp1 @ axis) * axis
    if np.linalg.norm(e_perp1) < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e_perp1 = np.cross(axis, ref)
    e_perp1 /= np.linalg.norm(e_perp1)

    u_ext = float(np.max(np.abs(rel_c @ e_perp1)))
    v_ext = float(np.max(np.abs(rel_c @ axis)))
    half_ext = min(0.5 * n, max(u_ext, v_ext) + 6.0)
    n_pix = max(int(round(2.0 * half_ext)), 64)
    grid_1d = np.linspace(-half_ext, half_ext, n_pix)
    uu, vv = np.meshgrid(grid_1d, grid_1d)
    sample_zyx = center_zyx[:, None, None] + e_perp1[:, None, None] * uu[None, :, :] + axis[:, None, None] * vv[None, :, :]

    sl_meas = map_coordinates(v_meas, sample_zyx, order=1, mode="constant", cval=0.0)
    sl_null = map_coordinates(v_null, sample_zyx, order=1, mode="constant", cval=0.0)
    sl_final = map_coordinates(v_final, sample_zyx, order=1, mode="constant", cval=0.0)
    sl_mask = map_coordinates(inside_m.astype(np.float32), sample_zyx, order=1, mode="constant", cval=0.0)
    null_rms_pct = 100.0 * float(np.sqrt(np.mean(v_null[inside_m] ** 2)) / max(np.sqrt(np.mean(v_final[inside_m] ** 2)), 1e-12))

    # --- Build 3-row figure ---
    fig = plt.figure(figsize=(16.5, 13.8), dpi=150)
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.0, 0.88, 1.05], hspace=0.34, wspace=0.62)

    rel_norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=1.5)
    cmap_rel = plt.get_cmap("RdBu_r").copy()
    cmap_rel.set_bad("#e8e8e8")
    cmap_c2 = plt.get_cmap("viridis").copy()
    cmap_c2.set_bad("#e8e8e8")

    ext_k = [0.0, k_max, 0.0, k_max]
    theta_arc = np.linspace(0.0, 0.5 * np.pi, 200)
    arc_x, arc_y = k_best * np.cos(theta_arc), k_best * np.sin(theta_arc)

    # Row 1, Col 1: 3D-FSC C^2
    ax0 = fig.add_subplot(gs[0, 0:2])
    im0 = ax0.imshow(img_c2, origin="lower", extent=ext_k, cmap=cmap_c2, vmin=0.0, vmax=1.0)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    if np.nanmin(img_gate) < 0.5 < np.nanmax(img_gate):
        ax0.contour(centers, centers, img_gate, levels=[0.5], colors="white", linestyles="--", linewidths=1.3)
    ax0.plot(arc_x, arc_y, color="lime", ls=":", lw=1.6)
    ax0.set(title=f"A. 3D-FSC $C^2$ (axis {np.round(axis, 2)})", xlabel="$k_\\perp$ (1/A)", ylabel="$k_\\parallel$ missing axis (1/A)")

    # Row 1, Col 2 (Vis 1): 2D Relative Cone Fill P_out / P_meas(s)
    ax1 = fig.add_subplot(gs[0, 2:4])
    im1 = ax1.imshow(img_rel, origin="lower", extent=ext_k, cmap=cmap_rel, norm=rel_norm)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="$P_{\\rm out} / P_{\\rm meas}(s)$")
    if np.nanmin(img_gate) < 0.5 < np.nanmax(img_gate):
        ax1.contour(centers, centers, img_gate, levels=[0.5], colors="k", linestyles="--", linewidths=1.4)
    ax1.plot(arc_x, arc_y, color="k", ls=":", lw=1.5)
    kpi_txt = f"Cone fill: {cone_fill:.0%}" if np.isfinite(cone_fill) else "Isotropic map"
    ax1.text(0.04, 0.94, kpi_txt, transform=ax1.transAxes, va="top", fontsize=9.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.3", alpha=0.9))
    ax1.set(title=f"B. 2D Relative Cone Fill (up to {best_res_A:.1f} A)", xlabel="$k_\\perp$ (1/A)", ylabel="$k_\\parallel$ missing axis (1/A)")

    # Row 1, Col 3 (Vis 4): Directional Sharpness Ellipse
    ax2 = fig.add_subplot(gs[0, 4:6])
    th = np.linspace(0.0, 2.0 * np.pi, 300)
    ax2.plot(np.cos(th), np.sin(th), "k--", lw=1.3, alpha=0.65, label="Isotropic (1.00)")
    ax2.plot(np.cos(th), rho_in * np.sin(th), color="tab:gray", ls=":", lw=2.0, label=f"Input ({rho_in:.2f})")
    ax2.plot(np.cos(th), rho_meas * np.sin(th), color="tab:blue", ls="--", lw=2.0, label=f"Measured only ({rho_meas:.2f})")
    ax2.fill(np.cos(th), rho_out * np.sin(th), color="tab:orange", alpha=0.16)
    ax2.plot(np.cos(th), rho_out * np.sin(th), color="tab:orange", lw=2.4, label=f"Sharpened ({rho_out:.2f})")
    lim = max(1.2, rho_in * 1.1, rho_out * 1.1)
    ax2.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
            xlabel="$u_\\perp$ (measured)", ylabel="$u_\\parallel$ (missing axis)",
            title=f"C. Sharpness Ellipse [{low_res_A:.0f}-{best_res_A:.1f} A]")
    ax2.axhline(0.0, color="0.85", lw=0.8); ax2.axvline(0.0, color="0.85", lw=0.8)
    ax2.legend(loc="lower center", fontsize=7.8, framealpha=0.9, ncol=2)
    ax2.grid(alpha=0.25)

    # Row 2 (Vis 2): Mollweide Orientation Spheres
    ax3 = fig.add_subplot(gs[1, 0:3], projection="mollweide")
    im3 = ax3.pcolormesh(lon_edges, lat_edges, sph_c2, cmap=cmap_c2, vmin=0.0, vmax=1.0, shading="flat")
    fig.colorbar(im3, ax=ax3, orientation="horizontal", fraction=0.065, pad=0.10, label="Mean $C^2$")
    for sign in (1.0, -1.0):
        a = sign * axis
        ax3.plot(np.arctan2(a[1], a[2]), np.arcsin(np.clip(a[0], -1.0, 1.0)), "*", color="red", ms=9, mec="white", mew=0.6)
    ax3.set_title(f"D. Orientation Sphere: Input $C^2$ [{low_res_A:.0f}-{best_res_A:.1f} A] ($\\star$ = missing axis)", pad=10)
    ax3.grid(alpha=0.35)

    ax4 = fig.add_subplot(gs[1, 3:6], projection="mollweide")
    im4 = ax4.pcolormesh(lon_edges, lat_edges, sph_rel, cmap=cmap_rel, norm=rel_norm, shading="flat")
    fig.colorbar(im4, ax=ax4, orientation="horizontal", fraction=0.065, pad=0.10, label="Mean $P_{\\rm out} / P_{\\rm meas}(s)$")
    for sign in (1.0, -1.0):
        a = sign * axis
        ax4.plot(np.arctan2(a[1], a[2]), np.arcsin(np.clip(a[0], -1.0, 1.0)), "*", color="black", ms=9, mec="white", mew=0.6)
    ax4.set_title(f"E. Orientation Sphere: Sharpened Fill [{low_res_A:.0f}-{best_res_A:.1f} A]", pad=10)
    ax4.grid(alpha=0.35)

    # Row 3 (Vis 3): Real-space Slices Aligned to Missing Axis
    ext_A = [-half_ext * sr, half_ext * sr, -half_ext * sr, half_ext * sr]
    vmin_v = float(np.percentile(sl_final, 1.0))
    vmax_v = max(float(np.percentile(sl_final, 99.5)), vmin_v + 1e-6)
    v_null_max = max(float(np.percentile(np.abs(sl_null), 99.5)), 1e-6)

    ax5 = fig.add_subplot(gs[2, 0:2])
    im5 = ax5.imshow(sl_meas, origin="lower", extent=ext_A, cmap="gray", vmin=vmin_v, vmax=vmax_v)
    fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    ax5.set(title="F. Real Space: Measured Only ($\\mathrm{gate}\\cdot R$)", xlabel="$u_\\perp$ (A)", ylabel="$u_\\parallel$ missing axis (A)")

    ax6 = fig.add_subplot(gs[2, 2:4])
    im6 = ax6.imshow(sl_null, origin="lower", extent=ext_A, cmap="RdBu_r", vmin=-v_null_max, vmax=v_null_max)
    fig.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)
    if np.nanmin(sl_mask) < 0.5 < np.nanmax(sl_mask):
        ax6.contour(np.linspace(-half_ext * sr, half_ext * sr, n_pix),
                    np.linspace(-half_ext * sr, half_ext * sr, n_pix),
                    sl_mask, levels=[0.5], colors="k", linestyles="--", linewidths=0.9, alpha=0.6)
    ax6.set(title=f"G. Missing-Cone Contribution (RMS {null_rms_pct:.1f}%)", xlabel="$u_\\perp$ (A)", ylabel="$u_\\parallel$ missing axis (A)")

    ax7 = fig.add_subplot(gs[2, 4:6])
    im7 = ax7.imshow(sl_final, origin="lower", extent=ext_A, cmap="gray", vmin=vmin_v, vmax=vmax_v)
    fig.colorbar(im7, ax=ax7, fraction=0.046, pad=0.04)
    ax7.set(title="H. Final Sharpened ($V_{\\rm meas} + V_{\\rm null}$)", xlabel="$u_\\perp$ (A)", ylabel="$u_\\parallel$ missing axis (A)")

    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)