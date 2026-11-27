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
                          res_thresh=0.143, low_res=10.0, n_iter=6):
    """Robust Huber-IRLS Guinier B-factor fit per cone from Re(F1 * F2*)."""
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
        return jnp.clip(-2.0 * slope, 0.0, 400.0), cut / (grid_size * sr), jnp.sum(valid) >= 4

    bf, fcap, ok = jax.vmap(fit_cone)(cross_powers, fsc_curves)
    med_b = jnp.nan_to_num(jnp.nanmedian(jnp.where(ok, bf, jnp.nan)), nan=0.0)
    med_f = jnp.nan_to_num(jnp.nanmedian(jnp.where(ok, fcap, jnp.nan)), nan=freq[-1])
    bf = jnp.where(ok, jnp.clip(bf, 0.0, jnp.maximum(2.0 * med_b, 250.0)), med_b)
    fcap = jnp.where(ok, fcap, med_f)
    env = jnp.exp(-0.25 * bf[:, None] * (jnp.minimum(freq[None, :], fcap[:, None]) ** 2)).at[:, 0].set(1.0)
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
    half = np.asarray(fourier_weight, dtype=np.float32)
    n = half.shape[0]
    neg = (-np.arange(n)) % n
    full = np.concatenate([half, half[np.ix_(neg, neg, n - np.arange(n // 2 + 1, n))]], axis=2)
    ImageHandler().write(np.fft.fftshift(full).astype(np.float32), output_path, overwrite=True)


def _compute_missing_cone_geometry(grid_size, sr, shell_np, flat_shell, mult_np, gate_amp, taper_1d,
                                   best_res_A, detect_low_res_A=10.0, wilson_res_A=4.5):
    """Detect missing-cone/wedge tensor and precompute null-space masks (DM + 3D structure tensor + power hinge)."""
    n_shells = grid_size // 2 + 1
    shells = np.arange(n_shells)
    ssum = lambda arr: np.bincount(flat_shell, weights=arr.ravel(), minlength=n_shells + 1)[:n_shells]
    _, unit_k = _rfft_unit_dirs(grid_size, as_jax=False)

    # 1. Missing-cone / missing-wedge covariance tensor over [detect_low_res_A -> best_res_A]
    det_lo = max(3, int(round((grid_size * sr) / float(detect_low_res_A))))
    det_bp = np.append(_cosine_ramp(shells, det_lo - 1.0, det_lo + 1.0) * taper_1d, 0.0)[shell_np]
    miss_w = mult_np * (1.0 - gate_amp) * det_bp
    miss_frac = float(np.sum(miss_w) / max(np.sum(mult_np * det_bp), 1.0))

    cov = np.array([[float(np.sum(miss_w * unit_k[r] * unit_k[c])) for c in range(3)] for r in range(3)])
    cov_norm = (cov / max(float(np.trace(cov)), 1e-12)).astype(np.float32)  # trace=1 in (z,y,x)
    cov_xyz = cov_norm[np.ix_([2, 1, 0], [2, 1, 0])].astype(np.float32)     # trace=1 in (x,y,z)
    _, eigvecs = np.linalg.eigh(cov_norm.astype(np.float64))
    ax_miss, ax_r1, ax_r2 = eigvecs[:, 2], eigvecs[:, 1], eigvecs[:, 0]

    def _mean_gate(ax):
        aw = mult_np * det_bp * (np.abs(unit_k[0] * ax[0] + unit_k[1] * ax[1] + unit_k[2] * ax[2]) >= 0.85)
        return float(np.sum(aw * gate_amp) / max(np.sum(aw), 1e-12))

    g_miss, g_r1, g_r2 = _mean_gate(ax_miss), _mean_gate(ax_r1), _mean_gate(ax_r2)
    g_ref = 0.5 * (g_r1 + g_r2) if g_r1 >= 0.75 * g_r2 else g_r2
    is_active = bool((miss_frac >= 0.05) and (g_r2 > 0.25) and (g_miss < 0.75 * g_r2))

    # 2. One-sided Fourier power hinge across ALL bands [detect_low_res_A -> best_res_A]
    #    floor 0.75 for d > 4.5 A (secondary-structure safe), 0.90 for d <= 4.5 A (Wilson regime)
    mw, xw = mult_np * gate_amp * det_bp, mult_np * (1.0 - gate_amp) * det_bp
    m_cnt, x_cnt = ssum(mw), ssum(xw)
    valid_s = ((m_cnt >= 16.0) & (x_cnt >= 16.0)).astype(np.float32)
    hinge_active = bool(is_active and (np.sum(valid_s) >= 2))
    a_idx = np.flatnonzero(((det_bp > 0.0) & (np.append(valid_s, 0.0)[shell_np] > 0.0)).ravel()).astype(np.int32)

    shell_res_A = (grid_size * sr) / np.maximum(shells, 1)
    shell_floor = np.where(shell_res_A <= float(wilson_res_A), 0.90, 0.75).astype(np.float32)

    # 3. Strictly positive-PSF Gaussian low-pass for real-space null-space DM (zero radial Gibbs ringing)
    sigma_dm_px = max(0.25 * (float(best_res_A) / float(sr)), 0.5)
    return {
        "active": is_active, "wilson_active": hinge_active,
        "hinge_lo_A": float(detect_low_res_A), "wilson_res_A": float(wilson_res_A),
        "missing_fraction": miss_frac, "gate_missing": g_miss, "gate_ref": g_ref,
        "missing_axis_zyx": ax_miss.astype(np.float32), "n_shells": int(n_shells),
        "cov_norm": jnp.asarray(cov_norm, dtype=jnp.float32),
        "cov_xyz": jnp.asarray(cov_xyz, dtype=jnp.float32),
        "gate": jnp.asarray(gate_amp, dtype=jnp.float32),
        "taper": jnp.asarray(np.append(taper_1d, 0.0)[shell_np], dtype=jnp.float32),
        "taper_dm": discrete_gauss_ft_3d(grid_size, sigma_dm_px ** 2),
        "active_idx": jnp.asarray(a_idx, dtype=jnp.int32),
        "active_shell": jnp.asarray(flat_shell[a_idx], dtype=jnp.int32),
        "measured_weights": jnp.asarray(mw.ravel()[a_idx], dtype=jnp.float32),
        "missing_weights": jnp.asarray(xw.ravel()[a_idx], dtype=jnp.float32),
        "measured_count": jnp.asarray(m_cnt, dtype=jnp.float32),
        "missing_count": jnp.asarray(x_cnt, dtype=jnp.float32),
        "valid_shells": jnp.asarray(valid_s, dtype=jnp.float32),
        "shell_floor": jnp.asarray(shell_floor, dtype=jnp.float32),
        "n_valid_shells": jnp.float32(max(float(np.sum(valid_s)), 1.0)),
    }


def _compute_deconv_weights(ft1, ft2, wiener_c2_3d, fsc_spherical, shell_idx, mult, sr,
                            envelope_3d=None, bfactor=None, low_res=10.0,
                            power_boost=1.0, max_gain=None, output_gain=0.0, oob_wall=0.1):
    """3D directional deconvolution operators with linear C^4 whitening (1.2), decoupled phase/amp gates (2.1), and MC plan (2.2)."""
    n = ft1.shape[0]
    n_shells = n // 2 + 1
    shell_np = np.asarray(shell_idx, dtype=np.int32)
    flat_shell = shell_np.ravel()
    mult_np = np.asarray(mult, dtype=np.float64)
    ssum = lambda arr: np.bincount(flat_shell, weights=arr.ravel(), minlength=n_shells + 1)[:n_shells]
    shells = np.arange(n_shells)
    shell_mult = np.maximum(ssum(mult_np), 1.0)

    c2 = np.clip(np.asarray(wiener_c2_3d, dtype=np.float64), 0.0, 1.0)
    conf = np.sqrt(c2)

    below_g = np.nonzero((shells >= 3) & (np.asarray(fsc_spherical) < 0.143))[0]
    global_s = max(int(below_g[0]) - 1, 3) if below_g.size else n_shells - 1
    res_w = mult_np * (conf >= 0.5)
    res_cnt = ssum(res_w)
    below_b = np.nonzero((shells >= 3) & ((res_cnt / shell_mult) < 0.10))[0]
    best_s = max(int(below_b[0]) - 1 if below_b.size else n_shells - 1, global_s)
    below_t = np.nonzero((shells >= 3) & ((ssum(mult_np * (conf >= 0.35)) / shell_mult) < 0.10))[0]
    tail_s = max(int(below_t[0]) - 1 if below_t.size else n_shells - 1, best_s)

    res_A, best_res_A = float(n * sr / global_s), float(n * sr / best_s)
    guinier_lo_A = float(low_res) if low_res is not None else min(max(2.0 * best_res_A, 6.0), (n * sr) / 3.0)

    if bfactor is not None or envelope_3d is None:
        freq_A = np.minimum(shells / (n * sr), best_s / (n * sr))
        env_1d = np.exp(-0.25 * (0.0 if bfactor is None else float(bfactor)) * (freq_A ** 2))
        env_raw = np.append(env_1d, env_1d[-1])[shell_np]
    else:
        env_raw = np.clip(np.asarray(envelope_3d, dtype=np.float64), 0.0, 1.0)
    env_raw[0, 0, 0] = 1.0

    # 2.1: gate_phase anchors weak coherent phases in data fit; gate_amp lets null-space MC rebuild missing amplitudes
    gate_amp = _cosine_ramp(conf, 0.30, 0.55)
    gate_phase = _cosine_ramp(conf, 0.12, 0.35)
    taper_1d = 1.0 - _cosine_ramp(shells, tail_s, tail_s + max(2, int(round(0.1 * tail_s))))
    taper = np.append(taper_1d, 0.0)[shell_np]
    taper_mc_1d = 1.0 - _cosine_ramp(shells, best_s, best_s + max(2, int(round(0.1 * best_s))))

    inv_env = 1.0 / np.maximum(env_raw, 1e-12)
    denom_r = np.maximum(res_cnt, 1e-12)
    valid_s = (shells >= 1) & (shells <= best_s) & (res_cnt > 0)
    peak_s = int(np.argmax(np.where(valid_s, ssum(res_w * c2 * inv_env) / denom_r, -np.inf))) if np.any(valid_s) else 1
    fit_auto = max_gain is None or max_gain <= 0
    fit_gain = float(max(1.0, (ssum(res_w * inv_env) / denom_r)[peak_s])) if fit_auto else float(max_gain)
    env_fit = (env_raw ** 4 + fit_gain ** -4.0) ** 0.25 if fit_gain > 1.0 else env_raw.copy()
    env_fit[0, 0, 0] = 1.0

    alpha = float(np.clip(power_boost, 0.0, 1.5))
    gain_fit = (gate_phase * c2 * (np.maximum(conf, 0.5) ** (-alpha)) / np.maximum(env_fit, 1e-12)) * taper
    gain_fit[0, 0, 0] = 1.0

    out_cap = 1e6 if output_gain <= 0 else float(output_gain)
    if fit_gain > 1.0 and out_cap > fit_gain:
        out_ratio = ((env_raw ** 4 + out_cap ** -4.0) ** 0.25) / np.maximum(env_fit, 1e-12)
        out_ratio[0, 0, 0] = 1.0
    else:
        out_ratio = np.ones_like(env_fit)

    gain_out = gain_fit / np.maximum(out_ratio, 1e-12)
    gain_out[0, 0, 0] = 1.0

    # 1.2: oob_wall=0.1 preserved + linear C^4-gated whitening (never amplifies low-SNR tail)
    inband = conf * np.sqrt(gate_phase) * taper
    forward_w = inband * out_ratio + float(oob_wall) * (1.0 - taper)
    target_w = inband * gain_fit
    forward_w[0, 0, 0] = target_w[0, 0, 0] = 1.0
    whiten_w = 1.0 + ((c2 ** 2) * gate_amp * taper) * (1.0 / np.maximum(out_ratio, 0.35) - 1.0)

    low_s = max(3, int(round((n * sr) / guinier_lo_A)))
    mean_p = 0.25 * (
        (np.asarray(ft1.real, np.float64) + np.asarray(ft2.real, np.float64)) ** 2
        + (np.asarray(ft1.imag, np.float64) + np.asarray(ft2.imag, np.float64)) ** 2
    )
    in_b = (shell_np >= low_s) & (shell_np <= best_s)
    wp = mult_np * (target_w ** 2) * mean_p
    band_snr = float(np.sum(wp[in_b] * c2[in_b]) / max(np.sum(wp[in_b] * (1.0 - c2[in_b])), 1e-30))

    mc = _compute_missing_cone_geometry(
        n, sr, shell_np, flat_shell, mult_np, gate_amp, taper_mc_1d, best_res_A,
        detect_low_res_A=guinier_lo_A, wilson_res_A=4.5,
    )
    return {
        "forward_weight": jnp.asarray(forward_w, jnp.float32),
        "target_weight": jnp.asarray(target_w, jnp.float32),
        "whiten_weight": jnp.asarray(whiten_w, jnp.float32),
        "gain_fit": jnp.asarray(gain_fit, jnp.float32),
        "gain_out": jnp.asarray(gain_out, jnp.float32),
        "envelope_raw": env_raw.astype(np.float32),
        "taper_3d": jnp.asarray(taper, jnp.float32),
        "output_ratio_min": float(np.min(out_ratio)),
        "missing_cone": mc, "res_A": res_A, "best_res_A": best_res_A,
        "guinier_lo_A": guinier_lo_A, "power_exp": 2.0 - alpha,
        "fit_gain_used": fit_gain, "fit_gain_auto": fit_auto,
        "fit_gain_res_A": float(n * sr / peak_s), "output_gain": float(output_gain),
        "band_snr": band_snr,
    }


def compute_fsc_weight(half1, half2, mask=None, mode="fsc_ref", directional=True,
                       n_cones=100, cone_angle=20.0, phase_randomize=True,
                       randomize_from_fsc=0.8, seed=0, sr=1.0, hard_cones=False, verbose=True,
                       bfactor=None, max_gain=None, output_gain=0.0, low_res=10.0,
                       power_boost=1.0, oob_wall=0.1):
    """3D FSC-derived Fourier weight and diagnostic/deconvolution dictionary."""
    load = lambda x: ImageHandler(x).getData() if isinstance(x, str) else x
    half1 = jnp.asarray(np.squeeze(np.asarray(load(half1))), dtype=jnp.float32)
    half2 = jnp.asarray(np.squeeze(np.asarray(load(half2))), dtype=jnp.float32)
    if half1.shape != half2.shape:
        raise ValueError(f"Half-map shapes differ: {half1.shape} vs {half2.shape}")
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

    shells = jnp.arange(n_shells)
    corr_from = start_shell + 2

    def _undo_mask_corr(c, rc):
        corr = jnp.where(shells >= corr_from, (c - rc) / jnp.maximum(1.0 - rc, 1e-3), c)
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

    cp_c = jnp.where(shells >= corr_from, cp_c - jnp.atleast_2d(cp_rand), cp_c)
    curves_fsc = curves_clip.at[:, 0].set(1.0)
    curves_wiener = (2.0 * curves_clip / (1.0 + curves_clip)).at[:, 0].set(1.0)
    curves_env, cone_bf = _fit_guinier_envelope(cp_c, curves_clip, n_shells, grid_size, sr, low_res=low_res)

    mode_curves = {
        "fsc_ref": jnp.sqrt(curves_wiener), "wiener": curves_wiener, "envelope": curves_env,
        "guinier_wiener": curves_env * curves_wiener, "fsc": curves_fsc,
        "wiener_deconv": curves_fsc, "wiener_denoising": curves_fsc,
    }
    if mode not in mode_curves:
        raise ValueError(f"Unknown FSC weighting mode: {mode}")

    scatter = lambda c: jnp.clip(
        _scatter_directional_curves(c, dirs, shell_idx, grid_size, cone_cos, cone_sigma, hard_cones)
        if directional else c[0][shell_idx], 0.0, 1.0
    )
    skip = mode in ("wiener_deconv", "wiener_denoising")
    weight = None if skip else scatter(mode_curves[mode].at[:, 0].set(1.0))
    snr_weight = weight if mode == "wiener" else (None if skip else scatter(curves_wiener))

    if directional:
        fsc_3d = np.asarray(scatter(jnp.clip(fsc_corr_dir, -1.0, 0.999).at[:, 0].set(1.0)))
    else:
        fsc_3d = np.clip(np.asarray(jnp.clip(fsc_corr_sph, -1.0, 0.999).at[0].set(1.0)[shell_idx]), 0.0, 1.0)

    resolution = fsc_resolution(fsc_corr_sph, sr, grid_size)
    noise_floor = fsc_noise_floor(fsc_3d, sr=sr, resolution=resolution)
    floor_hi = min(max(1.5 * noise_floor, 0.06), 0.13)
    fsc_den = fsc_3d * _cosine_ramp(fsc_3d, 0.4 * floor_hi, floor_hi)
    wiener_c2 = (2.0 * fsc_den / (1.0 + fsc_den)).astype(np.float32)

    b_iso = float(np.median(np.asarray(cone_bf))) if bfactor is None else float(bfactor)
    env_iso = guinier_envelope(grid_size, sr, b_iso, resolution)
    if max_gain is not None and max_gain > 0:
        env_iso = np.maximum(env_iso, 1.0 / float(max_gain))

    deconv = _compute_deconv_weights(
        ft1, ft2, wiener_c2, fsc_corr_sph, shell_idx, mult, sr,
        envelope_3d=scatter(curves_env), bfactor=bfactor, low_res=low_res,
        power_boost=power_boost, max_gain=max_gain, output_gain=output_gain, oob_wall=oob_wall,
    )
    if mode == "wiener_deconv":
        weight = deconv["gain_fit"]
    elif mode == "wiener_denoising":
        weight = jnp.asarray(wiener_c2)

    info = {
        "fsc_unmasked": np.asarray(fsc_unmasked), "fsc_masked": np.asarray(fsc_masked),
        "fsc_random": np.asarray(fsc_rand), "fsc_corrected": np.asarray(fsc_corr_sph),
        "resolution": resolution, "randomization_shell": start_shell, "n_shells": n_shells,
        "b_factors": np.asarray(cone_bf), "snr_weight": snr_weight, "noise_floor": noise_floor,
        "wiener_c2": wiener_c2, "envelope": env_iso, "b_iso": b_iso, **deconv,
    }
    if directional:
        info["fsc_directional"], info["directions"] = np.asarray(fsc_corr_dir), np.asarray(dirs)

    if verbose:
        gain_src = f"auto 1/E at {deconv['fit_gain_res_A']:.2f} A" if deconv["fit_gain_auto"] else "given"
        out_label = "no cap" if output_gain <= 0 else f"{output_gain:.0f}x"
        print(f"{bcolors.OKCYAN}###### 3D FSC confidence map ######{bcolors.ENDC}")
        print(f"  box {grid_size}^3 @ {sr:.3f} A/px | "
              f"{f'directional ({n_cones} cones, {cone_angle} deg)' if directional else 'spherical'}")
        if mask_j is not None and phase_randomize and start_shell < n_shells:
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