#!/usr/bin/env python


import os
import sys
import time
import random

import numpy as np
from tqdm import tqdm

from flax import nnx

from hax.utils import *


# Figure and movie colours: light (default), or dark on the page background of the hax docs dark mode
THEMES = {"light": {"dark": False, "bg": "white", "fg": "black", "line": "0.3"},
          "dark": {"dark": True, "bg": "#1e2029", "fg": "#e3e5ee", "line": "white"}}
THEME = dict(THEMES["light"])


def set_theme(name):
    THEME.update(THEMES[name])
    if THEME["dark"]:
        import matplotlib.pyplot as plt
        import pyvista as pv
        bg, fg = THEME["bg"], THEME["fg"]
        plt.rcParams.update({"figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg, "text.color": fg,
                             "axes.labelcolor": fg, "axes.edgecolor": fg, "xtick.color": fg, "ytick.color": fg,
                             "legend.facecolor": bg, "legend.edgecolor": fg})
        pv.global_theme.font.color = fg


def predict_latent_space(model, md_path, batch_size=8, load_images_to_ram=False, scratch_folder=None):
    from hax.generators import MetaDataGenerator

    model.eval()

    # Prepare metadata
    generator = MetaDataGenerator(md_path)

    # Prepare grain dataset
    if not load_images_to_ram:
        mmap_output_dir = scratch_folder if scratch_folder is not None else os.path.dirname(md_path)
        generator.prepare_grain_array_record(mmap_output_dir=mmap_output_dir, preShuffle=False, num_workers=4,
                                             precision=np.float16, group_size=1, shard_size=10000)

    # Prepare data loader
    data_loader = generator.return_grain_dataset(batch_size=batch_size, shuffle=False, num_epochs=1,
                                                 num_workers=4, load_to_ram=load_images_to_ram)
    steps_per_epoch = int(np.ceil(len(generator.md) / batch_size))

    # Jitted prediction functions
    @nnx.jit
    def predict_fn(model, x):
        return model(x)

    # Predict loop
    print(f"{bcolors.OKCYAN}\n###### Predicting latents... ######")

    # For progress bar (TQDM)
    pbar = tqdm(data_loader, file=sys.stdout, ascii=" >=", colour="green", total=steps_per_epoch,
                bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

    latent_space = np.zeros((len(generator.md), model.config["lat_dim"]), dtype=np.float32)
    for (x, labels) in pbar:
        if isinstance(x, tuple):
            x = x[0]

        latents_batch, _ = predict_fn(model, x)

        # Save to latent space
        latent_space[np.asarray(labels)] = np.asarray(latents_batch)

    return latent_space


def compute_energies_batched(cryopath, latents, batch_size=1024):
    latents = np.asarray(latents, dtype=np.float32)
    n_points = latents.shape[0]
    steps = int(np.ceil(n_points / batch_size))

    print(f"{bcolors.OKCYAN}\n###### Evaluating free energies... ######")

    # For progress bar (TQDM)
    pbar = tqdm(range(steps), file=sys.stdout, ascii=" >=", colour="green",
                bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

    energies = np.zeros(n_points, dtype=np.float32)
    for step in pbar:
        start, end = step * batch_size, min((step + 1) * batch_size, n_points)
        z_batch = latents[start:end]

        # Pad the last batch to a fixed size to avoid retracing the jitted energy function
        n_valid = end - start
        if n_valid < batch_size:
            z_batch = np.concatenate([z_batch, np.zeros((batch_size - n_valid, latents.shape[1]),
                                                        dtype=np.float32)], axis=0)

        energies_batch = np.asarray(cryopath.compute_free_energy_at(z_batch)).reshape(batch_size, -1)[:, 0]
        energies[start:end] = energies_batch[:n_valid]

        pbar.set_postfix_str(f"mean={energies[:end].mean():.5f} | min={energies[:end].min():.5f} "
                             f"| max={energies[:end].max():.5f}")

    return energies


def embed_latent_space(latent_space, n_components=2, method="pacmap", reducer=None, embedding=None, pcs=None,
                       **kwargs):
    """Low-dimensional embedding of the latent space for plotting"""
    latent_space = np.asarray(latent_space, dtype=np.float32)
    idx = np.arange(n_components) if pcs is None else np.asarray(pcs) - 1
    if reducer is None or embedding is None:
        if method == "pacmap":
            import pacmap
            reducer = pacmap.PaCMAP(n_components=n_components, save_tree=True, **kwargs)
            embedding = reducer.fit_transform(latent_space)
        elif method == "pca":
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=int(idx.max()) + 1, **kwargs).fit(latent_space)
            embedding = reducer.transform(latent_space)[:, idx]
        else:
            raise ValueError(f"method must be 'pacmap' or 'pca', got {method!r}")
    embedding = np.asarray(embedding, dtype=np.float32)

    if hasattr(reducer, "explained_variance_ratio_"):
        axis_names = [f"PC{i + 1} ({100 * reducer.explained_variance_ratio_[i]:.1f}%)" for i in idx]
        project = lambda X: np.asarray(reducer.transform(np.asarray(X, np.float32))[:, idx], np.float32)
    else:
        axis_names = [f"PaCMAP {i + 1}" for i in range(embedding.shape[1])]
        # PaCMAP embeds new points relative to the fitted cloud (its k-NN tree is kept with save_tree=True)
        project = lambda X: np.asarray(reducer.transform(np.asarray(X, np.float32), basis=latent_space),
                                       np.float32)
    return reducer, embedding, project, axis_names


def plot_path_energy_profile(energy, cumulative=None, path_features=None, init_color="lime", goal_color="red",
                             screenshot=None, axes=None, title=None, show=True, stops=None, uncertainty=None):
    """Energy profile along the path"""
    import matplotlib.pyplot as plt

    energy = np.asarray(energy, dtype=np.float32).ravel()
    if path_features is not None:
        path_features = np.asarray(path_features, dtype=np.float32)
        seg = np.linalg.norm(np.diff(path_features, axis=0), axis=-1)
        x, x_label = np.concatenate([[0.0], np.cumsum(seg)]), "arc length along path (feature space)"
    else:
        x, x_label = np.arange(len(energy)), "path node"

    n_axes = 2 if cumulative is not None else 1
    if axes is None:
        fig, axes = plt.subplots(n_axes, 1, figsize=(9, 3.2 * n_axes), sharex=True, squeeze=False)
    else:
        fig = axes[0].figure
    ax = axes[0, 0] if cumulative is not None else axes[0]
    if uncertainty is not None:
        ax.fill_between(x, energy - uncertainty, energy + uncertainty, color=THEME["line"], alpha=0.2, lw=0,
                        label="k-NN estimation error")
    ax.plot(x, energy, "-", color=THEME["line"], lw=1.5)
    ax.plot(x[1:-1], energy[1:-1], "o", color=THEME["line"], ms=4)
    ax.plot(x[0], energy[0], "o", color=init_color, ms=10, mec="k", label="init")
    ax.plot(x[-1], energy[-1], "o", color=goal_color, ms=10, mec="k", label="goal")
    barrier = int(np.argmax(energy))
    ax.axvline(x[barrier], color="0.7", ls="--", lw=1)
    ax.annotate(f"barrier {energy[barrier]:.3g}", (x[barrier], energy[barrier]), textcoords="offset points",
                xytext=(6, 6), fontsize=9)
    # Basins the path goes through: stops = (node positions, names)
    if stops is not None:
        pos, names = stops
        ax.plot(x[pos[1:-1]], energy[pos[1:-1]], "s", color="gold", ms=8, mec="k")
        for p, name in zip(pos, names):
            ax.annotate(name, (x[p], energy[p]), textcoords="offset points", xytext=(0, -16), ha="center",
                        fontsize=9, fontweight="bold")
    ax.set_ylabel("energy E(F)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    if cumulative is not None:
        cumulative = np.asarray(cumulative, dtype=np.float32).ravel()
        ax2 = axes[1, 0]
        ax2.plot(x, cumulative, "-", color="tab:blue", lw=1.5)
        ax2.set_ylabel("cumulative  ∫ E ds")
        ax2.grid(alpha=0.3)

    axes[-1, 0].set_xlabel(x_label) if cumulative is not None else axes[0].set_xlabel(x_label)
    if title is None:
        title = f"Energy profile along the path ({len(energy)} nodes)"
    if show:
        fig.suptitle(title)
        fig.tight_layout()
        if screenshot is not None:
            fig.savefig(screenshot, dpi=150)
        plt.show()
    else:
        ax.set_title(title)
    return fig


def _robust_norm(values):
    """Colour range of a free energy from its 0.5 and 99th percentiles, so that a few outliers do not flatten it"""
    from matplotlib.colors import Normalize

    lo, hi = np.percentile(np.asarray(values, np.float64), [0.5, 99.0])
    return Normalize(vmin=float(lo), vmax=float(max(hi, lo + 1e-6)))


def _draw_floor(ax, xy, values, norm, cmap, extent, bins, q=0.1, min_count=3):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from scipy.ndimage import gaussian_filter

    (x0, x1), (y0, y1) = extent
    ix = np.floor((xy[:, 0] - x0) / (x1 - x0) * bins[0]).astype(np.int64)
    iy = np.floor((xy[:, 1] - y0) / (y1 - y0) * bins[1]).astype(np.int64)
    # Points outside are dropped, not clamped into the edge bins
    inside = (ix >= 0) & (ix < bins[0]) & (iy >= 0) & (iy < bins[1])
    b, v = ix[inside] * bins[1] + iy[inside], np.asarray(values, np.float64)[inside]
    order = np.lexsort((v, b))
    count = np.bincount(b, minlength=bins[0] * bins[1])
    floor = np.full(count.size, np.nan)
    ok = count >= min_count
    floor[ok] = v[order][(np.cumsum(count) - count)[ok] + (q * (count[ok] - 1)).astype(np.int64)]
    floor, count = floor.reshape(bins), count.reshape(bins)
    rgba = plt.get_cmap(cmap)(norm(floor))
    typical = np.median(count[count >= min_count]) if ok.any() else 1.0
    rgba[..., 3] = np.where(np.isnan(floor), 0.0, np.clip(count / (0.25 * typical), 0.25, 1.0))
    ax.imshow(rgba.transpose(1, 0, 2), origin="lower", extent=(x0, x1, y0, y1), aspect="auto", interpolation="nearest")
    # Contours on a normalised smoothing, so that empty bins do not pull them
    m = ~np.isnan(floor)
    if m.sum() > 4:
        smooth = gaussian_filter(np.where(m, floor, 0.0), 1.0) / np.maximum(gaussian_filter(m * 1.0, 1.0), 1e-6)
        xc = x0 + (np.arange(bins[0]) + 0.5) * (x1 - x0) / bins[0]
        yc = y0 + (np.arange(bins[1]) + 0.5) * (y1 - y0) / bins[1]
        ax.contour(xc, yc, np.where(m, smooth, np.nan).T, levels=MaxNLocator(8).tick_values(norm.vmin, norm.vmax),
                   colors="white", linewidths=0.6, alpha=0.6)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def _draw_floor_auto(ax, coords, values, norm, cmap, bins=None):
    if bins is None:
        bins = int(np.clip(np.sqrt(len(coords) / 8), 40, 250))
    lo, hi = np.percentile(coords, [0.05, 99.95], axis=0)
    pad = 0.02 * (hi - lo) + 1e-6
    (x0, y0), (x1, y1) = lo - pad, hi + pad
    w, h = x1 - x0, y1 - y0
    shape = (bins, max(int(bins * h / w), 10)) if w >= h else (max(int(bins * w / h), 10), bins)
    return _draw_floor(ax, coords, values, norm, cmap, ((x0, x1), (y0, y1)), shape)


def _draw_path(ax, xy, energy=None, norm=None, cmap=None, color="white", hidden=None):
    from matplotlib.collections import LineCollection

    segs = np.stack([xy[:-1], xy[1:]], 1)
    style = "solid" if hidden is None else ["solid" if not h else (0, (2, 2)) for h in hidden]
    for width, c in ((5.0, "black"), (3.8, color)):
        if hidden is None:
            ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=width, solid_capstyle="round", zorder=4)
        else:
            ax.add_collection(LineCollection(segs, colors=c, lw=width, linestyles=style, capstyle="round", zorder=4))
    if energy is not None:
        energy = np.asarray(energy, np.float32).ravel()
        line = LineCollection(segs, cmap=cmap, norm=norm, lw=2.4, linestyles=style, zorder=5, capstyle="round")
        line.set_array(0.5 * (energy[1:] + energy[:-1]))
        ax.add_collection(line)
    for f in (0.3, 0.7):
        i = min(int(f * (len(xy) - 1)), len(xy) - 2)
        ax.annotate("", xy=xy[i + 1], xytext=xy[i], zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=16))


def plot_latent_space_2d(latent_space, values=None, values_name="value", method="pacmap", path=None,
                         path_energy=None, mode="floor", bins=None, cmap="viridis", point_size=2.0,
                         init_color="lime", goal_color="red", path_color="white", screenshot=None,
                         reducer=None, embedding=None, ax=None, show=True, basins=None, basin_names=None, pcs=None,
                         barrier=None):
    """Lightweight 2D view of the latent space embedded with PaCMAP (or PCA), coloured by ``values``"""
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    latent_space = np.asarray(latent_space, dtype=np.float32)
    reducer, embedding, project, axis_names = embed_latent_space(latent_space, 2, method, reducer, embedding, pcs)
    coords = embedding[:, :2]

    if values is None:
        values, values_name = coords[:, 0], axis_names[0]
    values = np.asarray(values, dtype=np.float32).ravel()
    if values.shape[0] != coords.shape[0]:
        raise ValueError(f"values has {values.shape[0]} entries, expected {coords.shape[0]}")

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 7.5))
    else:
        fig = ax.figure

    norm = _robust_norm(values)
    if bins is None:
        bins = int(np.clip(np.sqrt(len(coords) / 8), 40, 250))
    if mode == "floor":
        im = _draw_floor_auto(ax, coords, values, norm, cmap, bins)
        values_name += " (lowest per bin)"
    elif mode == "landscape":
        # Mean value per bin; empty bins stay transparent
        total, xe, ye = np.histogram2d(coords[:, 0], coords[:, 1], bins=bins, weights=values)
        count, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=[xe, ye])
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(count > 0, total / count, np.nan)
        im = ax.pcolormesh(xe, ye, mean.T, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        values_name += " (mean per bin)"
    elif mode == "scatter":
        order = np.argsort(values)   # high values drawn last so they are not buried
        im = ax.scatter(coords[order, 0], coords[order, 1], c=values[order], s=point_size, cmap=cmap, norm=norm,
                        linewidths=0, rasterized=True)
    else:
        raise ValueError(f"mode must be 'floor', 'landscape' or 'scatter', got {mode!r}")
    fig.colorbar(im, ax=ax, label=values_name, fraction=0.046, pad=0.02, extend="both")

    if path is not None:
        pxy = project(np.asarray(path, dtype=np.float32))[:, :2]
        has_energy = path_energy is not None and len(path_energy) == len(pxy)
        _draw_path(ax, pxy, path_energy if has_energy else None, norm, cmap, path_color)
        ax.scatter(*pxy[0], color=init_color, s=120, edgecolors="black", linewidths=1.2, zorder=6, label="init")
        ax.scatter(*pxy[-1], color=goal_color, s=120, edgecolors="black", linewidths=1.2, zorder=6, label="goal")
        ax.legend(loc="best")
    if barrier is not None:
        bx, by = project(np.asarray(barrier, np.float32).reshape(1, -1))[0, :2]
        ax.scatter(bx, by, marker="D", color="white", s=70, edgecolors="black", linewidths=1.2, zorder=7)
        ax.annotate("barrier", (bx, by), textcoords="offset points", xytext=(8, -14), fontsize=9, fontweight="bold",
                    color="white", zorder=8, path_effects=[pe.withStroke(linewidth=3, foreground="black")])

    if basins is not None:
        bxy = project(np.asarray(basins, dtype=np.float32))[:, :2]
        ax.scatter(bxy[:, 0], bxy[:, 1], marker="*", color="gold", s=260, edgecolors="black", linewidths=1.0,
                   zorder=7)
        for name, (bx, by) in zip(basin_names, bxy):
            ax.annotate(name, (bx, by), textcoords="offset points", xytext=(8, 8), fontsize=10, fontweight="bold",
                        zorder=8, color="white", path_effects=[pe.withStroke(linewidth=3, foreground="black")])

    ax.set_xlabel(axis_names[0])
    ax.set_ylabel(axis_names[1])
    ax.set_title(f"Latent space -- {method.upper()} ({latent_space.shape[0]} particles)")
    ax.set_aspect("equal", adjustable="datalim")
    if show:
        fig.tight_layout()
        if screenshot is not None:
            fig.savefig(screenshot, dpi=150)
        plt.show()
    return reducer, embedding, fig, ax


def path_plane(path_features, n=400):
    """Plane holding most of the path in CryoPath's space"""
    p = np.asarray(path_features, np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1))])
    dense = np.stack([np.interp(np.linspace(0.0, s[-1], n), s, c) for c in p.T], 1)
    centre = dense.mean(0)
    V = np.linalg.svd(dense - centre, full_matrices=False)[2][:2]
    V[0] *= np.sign(V[0] @ (dense[-1] - dense[0])) or 1.0
    bend = (dense - centre) @ V[1]
    V[1] *= 1.0 if bend.max() >= -bend.min() else -1.0
    return V.astype(np.float32), centre.astype(np.float32), dense.astype(np.float32)


def plot_path_plane_map(ax, cryopath, path_features, energy, energy_floor=0.0, basins=None, basin_names=None,
                        cmap="viridis", draw_path=True, init_color="lime", goal_color="red"):
    """CryoPath's space on the plane of the path (``path_plane``)"""
    import matplotlib.patheffects as pe

    V, centre, dense = path_plane(path_features)
    values = cryopath.feature_energies() - energy_floor
    norm = _robust_norm(values)
    sm = _draw_floor_auto(ax, (np.asarray(cryopath.F[...], np.float32) - centre) @ V.T, values, norm, cmap)
    ax.figure.colorbar(sm, ax=ax, label="E(F) - E_min (lowest per bin)", fraction=0.046, pad=0.02, extend="both")
    step = np.diff(dense, axis=0)
    inplane, length = np.linalg.norm(step @ V.T, axis=1), np.linalg.norm(step, axis=1)
    if draw_path:
        pxy = (dense - centre) @ V.T
        E = np.asarray(cryopath.compute_energy_from_features_at(dense)) - energy_floor
        # Mostly out of the plane: less than half of the step's squared length in it
        _draw_path(ax, pxy, E, norm, cmap, hidden=inplane ** 2 < 0.5 * length ** 2)
        ax.scatter(*pxy[0], color=init_color, s=120, edgecolors="black", linewidths=1.2, zorder=6, label="init")
        ax.scatter(*pxy[-1], color=goal_color, s=120, edgecolors="black", linewidths=1.2, zorder=6, label="goal")
        bx, by = (np.asarray(path_features, np.float32)[int(np.argmax(energy))] - centre) @ V.T
        ax.scatter(bx, by, marker="D", color="white", s=70, edgecolors="black", linewidths=1.2, zorder=7)
        ax.annotate("barrier", (bx, by), textcoords="offset points", xytext=(8, -14), fontsize=9, fontweight="bold",
                    color="white", zorder=8, path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    if basins is not None:
        bxy = (np.asarray(cryopath.features_at_latent(np.asarray(basins, np.float32))) - centre) @ V.T
        ax.scatter(bxy[:, 0], bxy[:, 1], marker="*", color="gold", s=220, edgecolors="black", linewidths=1.0,
                   zorder=7)
        for name, (x, y) in zip(basin_names, bxy):
            ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, 8), fontsize=10, fontweight="bold",
                        zorder=8, color="white", path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    ax.set_xlabel("path axis 1 (init to goal)")
    ax.set_ylabel("path axis 2")
    ax.set_title(f"Plane of the path in CryoPath space ({100 * inplane.sum() / max(length.sum(), 1e-12):.0f}% of "
                 f"its length in the plane)", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    return V, centre


def plot_path_summary(latent_space, energies, path, path_energy, energy, cumulative, path_features,
                      planner="path", method="pca", values_name="free energy", screenshot=None, reducer=None,
                      embedding=None, basins=None, basin_names=None, stops=None, show=True,
                      cryopath=None, energy_floor=0.0, uncertainty=None, **landscape_kwargs):
    import matplotlib.pyplot as plt

    plane = cryopath is not None and cryopath.F.shape[1] >= 2
    fig = plt.figure(figsize=(17, 7.5 if not plane else 9.5))
    grid = fig.add_gridspec(1 + (cumulative is not None) + plane, 2, width_ratios=[1.25, 1.0],
                            hspace=0.08 if not plane else 0.3, wspace=0.18)
    ax_map = fig.add_subplot(grid[:, 0])
    ax_energy = fig.add_subplot(grid[0, 1])
    ax_cum = fig.add_subplot(grid[1, 1], sharex=ax_energy) if cumulative is not None else None
    ax_plane = fig.add_subplot(grid[-1, 1]) if plane else None
    if cumulative is not None:
        ax_energy.tick_params(labelbottom=False)

    reducer, embedding, _, _ = plot_latent_space_2d(latent_space, values=energies, values_name=values_name,
                                                    method=method, path=path, path_energy=path_energy,
                                                    reducer=reducer, embedding=embedding, ax=ax_map, show=False,
                                                    basins=basins, basin_names=basin_names, **landscape_kwargs)
    plot_path_energy_profile(energy, cumulative=cumulative, path_features=path_features,
                             axes=(ax_energy, ax_cum), title=f"Energy profile ({len(energy)} nodes)", show=False,
                             stops=stops, uncertainty=uncertainty)
    if plane:
        ax_energy.margins(y=0.15)
        plot_path_plane_map(ax_plane, cryopath, path_features, energy, energy_floor, basins=basins,
                            basin_names=basin_names, cmap=landscape_kwargs.get("cmap", "viridis"))

    fig.suptitle(f"Path planning: {planner}", fontsize=15, fontweight="bold")
    fig.tight_layout()
    if screenshot is not None:
        fig.savefig(screenshot, dpi=150)
    if show:
        plt.show()
    return reducer, embedding, fig


def plot_path_refinement(cryopath, info, stops=None, bins=150, screenshot=None, show=True):
    """Planner path against its string refinement"""
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    grad_fn = jax.jit(jax.grad(lambda x: cryopath.compute_energy_from_features_at(x).sum()))
    F = np.asarray(cryopath.F[...])
    E_floor = info["energy_floor"]

    def along(path, n=None):
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=-1))])
        t = s if n is None else np.linspace(0.0, s[-1], n)
        x = np.stack([np.interp(t, s, c) for c in np.asarray(path).T], 1).astype(np.float32)
        g = np.asarray(grad_fn(jnp.asarray(x)))
        tangent = np.gradient(x, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        perp = np.linalg.norm(g - (g * tangent).sum(1, keepdims=True) * tangent, axis=1)
        return dict(x=x, arc=t, E=np.asarray(cryopath.compute_energy_from_features_at(jnp.asarray(x))) - E_floor,
                    perp=perp, dist=np.asarray(cryopath.feature_nn_fn(np.ascontiguousarray(x)))[:, 0])

    # The planner path at the density of the string, which is measured at its own images
    curves = (("planner path", "#eb6834", along(info["path_features_raw"], len(info["path_features"]))),
              ("refined string", "#2a78d6", along(info["path_features"])))

    fig = plt.figure(figsize=(17, 9))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.25, 1.0], hspace=0.08, wspace=0.32, left=0.05, right=0.98, top=0.92,
                            bottom=0.07)
    ax_map = fig.add_subplot(grid[:, 0])
    ax_energy = fig.add_subplot(grid[0, 1])
    ax_perp = fig.add_subplot(grid[1, 1], sharex=ax_energy)
    ax_dist = fig.add_subplot(grid[2, 1], sharex=ax_energy)

    # Low energies stay light grey so that they differ from the empty bins and both lines read on top
    energies = cryopath.feature_energies() - E_floor
    total, xe, ye = np.histogram2d(F[:, 0], F[:, 1], bins=bins, weights=energies)
    count, _, _ = np.histogram2d(F[:, 0], F[:, 1], bins=[xe, ye])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    lo, hi = np.nanpercentile(mean, [1, 99])
    im = ax_map.pcolormesh(xe, ye, mean.T, cmap="Greys", vmin=lo - 0.25 * (hi - lo), vmax=hi, shading="flat",
                           rasterized=True)
    # Bar trimmed to the energies: the colour range starts below them
    fig.colorbar(im, ax=ax_map, label="mean E(F) - E_min per bin", fraction=0.046, pad=0.02).ax.set_ylim(0.0, hi)

    for name, color, c in curves:
        ax_map.plot(c["x"][:, 0], c["x"][:, 1], "-", color=color, lw=2.0, label=name)
        ax_energy.plot(c["arc"], c["E"], "-", color=color, lw=1.5, label=f"{name} (max {c['E'].max():.3g})")
        ax_perp.plot(c["arc"], c["perp"], "-", color=color, lw=1.5, label=f"{name} (median {np.median(c['perp']):.2g})")
        ax_dist.plot(c["arc"], c["dist"], "-", color=color, lw=1.5, label=f"{name} (max {c['dist'].max():.2g})")

    # Basins the route goes through, on the refined path
    refined = np.asarray(info["path_features"])
    pos, names = stops if stops is not None else ([0, len(refined) - 1], ["init", "goal"])
    ax_map.plot(refined[pos, 0], refined[pos, 1], "o", color="gold", ms=9, mec="k", zorder=5)
    for p, name in zip(pos, names):
        ax_map.annotate(name, refined[p, :2], textcoords="offset points", xytext=(8, 8), fontsize=10, fontweight="bold")

    sample = F[np.random.default_rng(0).choice(len(F), min(2000, len(F)), replace=False)]
    spacing = np.median(np.asarray(cryopath.feature_nn_fn(np.ascontiguousarray(sample)))[:, 1])
    ax_dist.axhline(spacing, color="0.5", ls="--", lw=1, label=f"median particle spacing ({spacing:.2g})")

    ax_map.set_xlabel("F1")
    ax_map.set_ylabel("F2")
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.legend(loc="best")
    ax_energy.set_ylabel("E(F) - E_min")
    ax_perp.set_ylabel("|perp. grad E|")
    ax_dist.set_ylabel("distance to nearest particle")
    ax_dist.set_xlabel("arc length along path (feature space)")
    for ax in (ax_energy, ax_perp, ax_dist):
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
    ax_energy.tick_params(labelbottom=False)
    ax_perp.tick_params(labelbottom=False)

    fig.suptitle("String refinement: planner path vs minimum free energy path", fontsize=15, fontweight="bold")
    if screenshot is not None:
        fig.savefig(screenshot, dpi=150)
    if show:
        plt.show()
    return fig


def path_frames(cryopath, path_features, energy, stops, n_frames=150, pause=12):
    """Latents of the movie frames"""
    path_features = np.asarray(path_features, np.float32)
    stop_pos, stop_names, stop_latents = stops

    # Latent of every path node: its nearest particle (the stops keep their exact latents)
    node_idx = np.asarray(cryopath.feature_nn_idx_fn(np.ascontiguousarray(path_features)))[:, 0]
    node_latents = np.asarray(cryopath.latent_space[...])[node_idx]
    node_latents[stop_pos] = np.asarray(stop_latents, np.float32)

    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_features, axis=0), axis=-1))])
    s_frames = np.sort(np.concatenate([np.linspace(0.0, s[-1], n_frames), np.repeat(s[stop_pos], pause)]))

    j = np.clip(np.searchsorted(s, s_frames, side="right") - 1, 0, len(s) - 2)
    t = ((s_frames - s[j]) / np.maximum(s[j + 1] - s[j], 1e-12))[:, None]
    latents = ((1.0 - t) * node_latents[j] + t * node_latents[j + 1]).astype(np.float32)

    # Basin name at a stop, "A -> B" between stops
    s_stops = s[stop_pos]
    k = np.clip(np.searchsorted(s_stops, s_frames, side="right") - 1, 0, len(s_stops) - 2)
    at_stop = [np.flatnonzero(np.isclose(f, s_stops)) for f in s_frames]
    labels = [stop_names[a[0]] if len(a) else f"{stop_names[i]} -> {stop_names[i + 1]}" for a, i in zip(at_stop, k)]
    return latents, s_frames, np.interp(s_frames, s, energy), labels, s


AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def auto_camera(coords, weights, view=None, n_dirs=1000, snap=0.9, flip=2.0, elongated=1.3):
    """Camera direction (camera at +view) maximising the in-plane motion of the visible Gaussians
     times the projected area of the structure, searched over a sphere of directions."""
    from scipy.spatial import cKDTree

    mean = coords.mean(0)
    disp = coords - mean
    motion = np.einsum("fgi,fgj,g->gij", disp, disp, weights)            # per-Gaussian motion tensor
    pixel = 2.0 * float(np.median(cKDTree(mean).query(mean, k=2)[0][:, 1]))

    def plane(v):
        e1 = np.cross(v, (1.0, 0.0, 0.0) if abs(v[0]) < 0.9 else (0.0, 1.0, 0.0))
        e1 /= np.linalg.norm(e1)
        return np.stack([e1, np.cross(v, e1)], 1)

    def pixels(v):
        ij = np.floor(mean @ plane(v) / pixel).astype(np.int64)
        ij -= ij.min(0)
        return ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]

    def visible(v):
        key = pixels(v)
        front = np.full(key.max() + 1, -np.inf)
        np.maximum.at(front, key, mean @ v)
        return mean @ v >= front[key] - 1.5 * pixel

    def visible_motion(v):
        inplane = np.trace(motion, axis1=1, axis2=2) - np.einsum("i,gij,j->g", v, motion, v)
        return float((inplane * visible(v)).sum())

    def area(v):
        return len(np.unique(pixels(v)))

    def sign_axis(v):
        v = v * np.sign(v[np.argmax(np.abs(v))])
        return -v if visible_motion(-v) > flip * visible_motion(v) else v

    axes = np.array([AXES[a] for a in "xyz"])

    centred = mean - np.average(mean, axis=0, weights=weights)
    lam, vec = np.linalg.eigh((centred * weights[:, None]).T @ centred)
    long_axis = None
    if lam[2] > elongated ** 2 * lam[1]:
        long_axis = vec[:, 2]
        if np.abs(axes @ long_axis).max() > 0.995:          # within 6 degrees: aligned with the box
            long_axis = axes[np.argmax(np.abs(axes @ long_axis))]
        long_axis = long_axis * np.sign(long_axis[np.argmax(np.abs(long_axis))])
        amount, side = np.trace(motion, axis1=1, axis2=2), centred @ long_axis
        if amount[side < 0].sum() > flip * amount[side > 0].sum():
            long_axis = -long_axis

    if view is None:
        if long_axis is None:
            i = np.arange(n_dirs) + 0.5
            phi, theta = np.arccos(1.0 - i / n_dirs), np.pi * (1.0 + 5 ** 0.5) * i      # half sphere: axes
            dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
            snap_axes = axes
        else:
            t = np.pi * (np.arange(n_dirs) + 0.5) / n_dirs                              # half circle around the axis
            dirs = np.stack([np.cos(t), np.sin(t)], 1) @ plane(long_axis).T
            snap_axes = axes[np.abs(axes @ long_axis) < 1e-6]
        dirs = np.concatenate([dirs, snap_axes])
        vm = np.array([max(visible_motion(v), visible_motion(-v)) for v in dirs])
        score = vm / vm.max() * np.array([area(v) for v in dirs], float)
        n = len(snap_axes)
        snapped = n > 0 and score[-n:].max() >= snap * score.max()
        view = sign_axis(dirs[len(dirs) - n + np.argmax(score[-n:])] if snapped else dirs[np.argmax(score)])
    else:
        view = np.array(AXES[view[-1]]) * (-1.0 if view.startswith("-") else 1.0)
        snapped = True

    # Up: least in-plane motion of the visible Gaussians (main motion horizontal), aligned to an axis if snapped
    E = plane(view)
    m2 = E.T @ np.einsum("gij,g->ij", motion, visible(view)) @ E
    up = E @ np.linalg.eigh(m2)[1][:, 0]
    if snapped:
        up = axes[np.argmax(np.abs(axes @ up) * (np.abs(axes @ view) < 0.5))]
    if long_axis is not None and abs(long_axis @ view) < 0.9:
        up = long_axis - (long_axis @ view) * view
        up /= np.linalg.norm(up)
    total = np.trace(motion.sum(0))
    return view, up, float((total - view @ motion.sum(0) @ view) / max(total, 1e-12))


def auto_level(volumes, positions, amplitudes, rest, upsample=1, n_regions=50, coverage=0.75):
    """Highest isosurface level keeping ``coverage`` of the mass of every region inside the surface in every frame given"""
    from scipy.ndimage import map_coordinates
    from sklearn.cluster import KMeans

    labels = KMeans(n_regions, n_init=1, random_state=0).fit(rest).labels_
    mass = np.bincount(labels, weights=amplitudes.mean(0), minlength=n_regions)
    regions = np.flatnonzero(mass >= 0.25 * np.median(mass))          # skip regions of weak, stray Gaussians
    level = np.inf
    for vol, pos, amp in zip(volumes, positions, amplitudes):
        dens = map_coordinates(vol, ((pos + 0.5) * upsample - 0.5)[:, ::-1].T, order=1)
        for r in regions:
            order = np.argsort(dens[labels == r])
            cum = np.cumsum(amp[labels == r][order])
            level = min(level, dens[labels == r][order][np.searchsorted(cum, (1.0 - coverage) * cum[-1])])
    return float(level)


def write_path_movie(model, cryopath, path_features, energy, stops, filename, n_frames=150, pause=12, fps=24,
                     level=None, batch_size=8, height=1080, landscape=False, upsample=2, view=None, coverage=0.75,
                     energy_floor=0.0, uncertainty=None):
    """MP4 of the decoded maps along the path"""
    import jax
    import shutil
    import subprocess
    import pyvista as pv
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from scipy.spatial import cKDTree
    from hax.utils.cryopath import decode_gaussians

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")
    latents, s_frames, e_frames, labels, s_nodes = path_frames(cryopath, path_features, energy, stops,
                                                               n_frames, pause)
    sr = float(model.sr)

    # Layout designed at 720 px height and scaled; even sizes for yuv420p
    sc = height / 720.0
    size_3d = (2 * round(400 * sc), 2 * round(360 * sc))
    size_right = (2 * round((320 if landscape else 280) * sc), size_3d[1])

    @nnx.jit
    def gaussians_fn(model, z):
        coords, values = decode_gaussians(model, z)
        return coords + 0.5 * model.xsize, values

    @nnx.jit
    def volumes_fn(model, z):
        vols = model.decode_volume(z)
        if upsample > 1:
            vols = jax.image.resize(vols, vols.shape[:1] + tuple(upsample * n for n in vols.shape[1:]), "cubic")
        return vols

    def decode(fn, z):
        # Fixed batch size: no retracing
        n = len(z)
        z = np.concatenate([z, np.repeat(z[-1:], max(batch_size - n, 0), 0)])
        out = fn(model, z)
        return [np.asarray(o)[:n] for o in out] if isinstance(out, tuple) else np.asarray(out)[:n]

    # Gaussians of every frame (in A): camera, displacement colouring and framing
    coords, values = map(np.concatenate, zip(*[decode(gaussians_fn, latents[i:i + batch_size])
                                               for i in range(0, len(latents), batch_size)]))
    coords *= sr
    disp = np.linalg.norm(coords - coords[:1], axis=-1)
    clim = [0.0, max(float(np.percentile(disp, 99.5)), 1e-6)]
    view, up, visible = auto_camera(coords, np.abs(values).mean(0) + 1e-12, view=view)
    print(f"movie camera: view {np.round(view, 3)}, up {np.round(up, 3)}, {100 * visible:.1f}% of the motion "
          f"in the image plane")

    if level is None:
        sample = np.linspace(0, len(latents) - 1, 5).astype(int)
        level = auto_level(decode(volumes_fn, latents[sample]), coords[sample] / sr, np.abs(values[sample]),
                           coords.mean(0) / sr, upsample, coverage=coverage)
    print(f"movie isosurface level {level:.4g}")

    # 3D panel: orthographic camera fitted to the extent of every frame in the image plane
    plotter = pv.Plotter(off_screen=True, window_size=size_3d)
    plotter.set_background(THEME["bg"])
    plotter.enable_anti_aliasing("ssaa")
    pts = coords.reshape(-1, 3)
    right = np.cross(view, up)
    (u_lo, u_hi), (r_lo, r_hi) = np.percentile(pts @ up, [0.1, 99.9]), np.percentile(pts @ right, [0.1, 99.9])
    centre = pts.mean(0)
    focal = centre + up * (0.5 * (u_lo + u_hi) - centre @ up) + right * (0.5 * (r_lo + r_hi) - centre @ right)
    pad = 4.0 * sr
    # Map framed in the left part of the panel, vertical colour bar on the right
    usable = 0.82
    scale = 1.08 * max(0.5 * (u_hi - u_lo) + pad, (0.5 * (r_hi - r_lo) + pad) * size_3d[1] / (usable * size_3d[0]))
    focal = focal + np.cross(up, view) * (1.0 - usable) * size_3d[0] / size_3d[1] * scale
    plotter.camera.focal_point = focal
    plotter.camera.position = focal + view * 4.0 * float(np.ptp(pts, axis=0).max())
    plotter.camera.up = up
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = scale
    plotter.reset_camera_clipping_range()
    bar_args = {"title": "displacement (A)", "color": THEME["fg"], "title_font_size": int(14 * sc),
                "label_font_size": int(13 * sc), "vertical": True, "position_x": 0.86, "position_y": 0.15,
                "width": 0.05, "height": 0.7}

    # Right panel: (landscape and) energy profile; static parts cached, moving artists blitted on top
    dpi = 100 * sc
    fig = Figure(figsize=((size_right[0] + 0.5) / dpi, (size_right[1] + 0.5) / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    moving = []
    if landscape:
        ax_land, ax = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.4, 1.0]})
        basins = dict(zip(stops[1], stops[2]))
        V, centre = plot_path_plane_map(ax_land, cryopath, path_features, energy, energy_floor,
                                        basins=np.stack(list(basins.values())), basin_names=list(basins),
                                        draw_path=False)
        # Frame positions on the path at the arc lengths of the energy profile
        at = np.stack([np.interp(s_frames, s_nodes, c) for c in np.asarray(path_features, np.float32).T], 1)
        trail_xy = (at - centre) @ V.T
        ax_land.plot(trail_xy[:, 0], trail_xy[:, 1], "-", color="black", lw=2.6, alpha=0.6)
        ax_land.plot(trail_xy[:, 0], trail_xy[:, 1], "-", color="white", lw=1.0, alpha=0.9)
        ax_land.set_title("free energy, plane of the path")
        (trail,) = ax_land.plot([], [], "-", color="tab:red", lw=2.5, animated=True)
        (current,) = ax_land.plot([], [], "o", color="tab:red", ms=9, mec="k", animated=True)
        # Basin labels redrawn over the trail
        moving += [(ax_land, trail)] + [(ax_land, label) for label in ax_land.texts] + [(ax_land, current)]
    else:
        ax = fig.add_subplot(111)
    if uncertainty is not None:
        ax.fill_between(s_nodes, energy - uncertainty, energy + uncertainty, color=THEME["line"], alpha=0.2, lw=0,
                        label="k-NN estimation error")
        ax.legend(loc="best", fontsize=8)
    ax.plot(s_nodes, energy, "-", color=THEME["line"], lw=1.5)
    for p, name in zip(stops[0], stops[1]):
        ax.plot(s_nodes[p], energy[p], "s", color="gold", ms=8, mec="k")
        ax.annotate(name, (s_nodes[p], energy[p]), textcoords="offset points", xytext=(0, -16), ha="center",
                    fontsize=9, fontweight="bold")
    cursor = ax.axvline(0.0, color="tab:red", lw=1, animated=True)
    (marker,) = ax.plot([0.0], [e_frames[0]], "o", color="tab:red", ms=10, mec="k", animated=True)
    moving += [(ax, cursor), (ax, marker)]
    ax.set_xlabel("arc length along path (feature space)")
    ax.set_ylabel("energy E(F)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)

    w, h = size_3d[0] + size_right[0], size_3d[1]
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vcodec", "libx264", "-preset", "slow",
                               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", filename],
                              stdin=subprocess.PIPE)

    print(f"{bcolors.OKCYAN}\n###### Rendering path movie ({len(latents)} frames, {w}x{h})... ######")
    mesh = None
    for start in _tqdm_steps(len(latents), batch_size):
        for f, vol in enumerate(decode(volumes_fn, latents[start:start + batch_size]), start):
            # Half-pixel centres of the resize: keeps the grid aligned with the Gaussians
            grid = pv.ImageData(dimensions=vol.shape[::-1], spacing=(sr / upsample,) * 3,
                                origin=(sr * (0.5 / upsample - 0.5),) * 3)
            grid.point_data["density"] = vol.ravel()
            # Normals from the density gradient: same shading as smooth_shading at a fraction of the cost
            surface = grid.contour([level], scalars="density", method="flying_edges", compute_normals=True)
            if surface.n_points > 0:
                surface["displacement (A)"] = disp[f][cKDTree(coords[f]).query(surface.points, workers=-1)[1]]
                # PyVista < 0.48 colours by the active scalars, which copy_from would take from the contour (density)
                surface.set_active_scalars("displacement (A)")
                # Re-adding the mesh every frame took most of the frame time, so it is updated in place
                if mesh is None:
                    plotter.add_mesh(surface, scalars="displacement (A)", cmap="viridis", clim=clim,
                                     interpolation="gouraud", name="map", reset_camera=False,
                                     scalar_bar_args=bar_args)
                    mesh = plotter.actors["map"].mapper.dataset
                else:
                    mesh.copy_from(surface)
            if mesh is not None:
                plotter.actors["map"].visibility = surface.n_points > 0
            plotter.add_text(labels[f], position="upper_left", color=THEME["fg"], font_size=int(14 * sc), name="label")
            plotter.reset_camera_clipping_range()
            plotter.render()

            canvas.restore_region(background)
            cursor.set_xdata([s_frames[f]])
            marker.set_data([s_frames[f]], [e_frames[f]])
            if landscape:
                trail.set_data(trail_xy[:f + 1, 0], trail_xy[:f + 1, 1])
                current.set_data([trail_xy[f, 0]], [trail_xy[f, 1]])
            for a, artist in moving:
                a.draw_artist(artist)
            canvas.blit(fig.bbox)

            frame = np.concatenate([plotter.screenshot(return_img=True)[..., :3],
                                    np.asarray(canvas.buffer_rgba())[:h, :size_right[0], :3]], axis=1)
            ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    plotter.close()
    print(f"movie written to {filename}")


def write_path_states(model, cryopath, path_features, energy, uncertainty, stops, folder, n_states, batch_size=8):
    """Maps decoded at ``n_states`` points equally spaced in arc length along the path (ends included)"""
    from xmipp_metadata.image_handler import ImageHandler

    latents, s, e, labels, s_nodes = path_frames(cryopath, path_features, energy, stops, n_states, pause=0)
    os.makedirs(folder, exist_ok=True)
    decode = nnx.jit(lambda model, z: model.decode_volume(z))
    for start in range(0, n_states, batch_size):
        for i, vol in enumerate(np.asarray(decode(model, latents[start:start + batch_size])), start + 1):
            ImageHandler().write(vol, os.path.join(folder, f"state_{i:02d}.mrc"), overwrite=True, sr=float(model.sr))
    np.save(os.path.join(folder, "latents.npy"), latents)
    np.savez(os.path.join(folder, "states.npz"), arc_length=s, energy=e, uncertainty=np.interp(s, s_nodes, uncertainty),
             labels=np.array(labels))
    print(f"{n_states} maps along the path written to {folder}")


def _kabsch(P, Q):
    """R, t with Q ~ P @ R.T + t"""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = (U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    return R, qc - R @ pc


def _rigid_residuals(X, members):
    """Mean squared residual of every point of X (frames, points, 3) under the rigid motion of ``members``"""
    r = np.zeros(X.shape[1])
    for t in range(1, len(X)):
        R, tr = _kabsch(X[0, members], X[t, members])
        r += ((X[0] @ R.T + tr - X[t]) ** 2).sum(-1)
    return r / max(len(X) - 1, 1)


def rigid_domains(X, weights, n_sub=1500, k_max=6, explain=0.75, min_size=0.005, seed=0):
    """Rigid domains of the Gaussians along the path"""
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    from sklearn.cluster import SpectralClustering

    strong = np.flatnonzero(weights >= np.percentile(weights, 20))
    Xg = X[:, strong].astype(np.float64)
    disp = np.linalg.norm(Xg - Xg[:1], axis=-1)
    motion = max(float((disp[1:] ** 2).mean()), 1e-12)
    n_sub = min(len(strong), n_sub)
    mobile = np.argsort(-disp.max(0))[:n_sub // 5]
    others = np.setdiff1d(np.arange(len(strong)), mobile)
    sub = np.concatenate([mobile, np.random.default_rng(seed).choice(others, n_sub - len(mobile), replace=False)])
    s1 = s2 = 0.0
    for x in Xg[:, sub]:
        d = cdist(x, x)
        s1, s2 = s1 + d, s2 + d * d
    S = np.sqrt(np.maximum(s2 / len(Xg) - (s1 / len(Xg)) ** 2, 0.0))
    A = np.exp(-(S / max(0.1 * float(np.percentile(disp.max(0), 99)), 1e-6)) ** 2)
    # Past the first fit, one more domain only if it at least halves what is left unexplained
    best = None
    for k in range(1, k_max + 1):
        lab = np.zeros(n_sub, int) if k == 1 else \
            SpectralClustering(k, affinity="precomputed", random_state=seed).fit(A).labels_
        ids = [c for c in range(k) if (lab == c).mean() >= min_size and (lab == c).sum() >= 4]
        res = np.stack([_rigid_residuals(Xg, sub[lab == c]) for c in ids], 1)
        # A cut through a hinge leaves a domain's least mobile end with its neighbour: refit and reassign
        for _ in range(5):
            new = np.asarray(ids)[np.argmin(res[sub], 1)]
            if (new == lab).all() or min((new == c).sum() for c in ids) < 4:
                break
            lab = new
            res = np.stack([_rigid_residuals(Xg, sub[lab == c]) for c in ids], 1)
        left = float(res.min(1).mean()) / motion
        if best is None:
            if left <= 1.0 - explain:
                best = lab, ids, left
        elif left < 0.5 * best[2] and best[2] - left > 0.02:
            best = lab, ids, left
        else:
            break
    if best is None:
        return None, float(np.sqrt(left * motion)), float(np.sqrt(motion))
    lab, ids, left = best
    labels = np.argmin(np.stack([_rigid_residuals(X, strong[sub[lab == c]]) for c in ids], 1), 1)
    nn = cKDTree(X[0]).query(X[0], k=12)[1]
    for _ in range(2):
        labels = np.array([np.bincount(row, minlength=len(ids)).argmax() for row in labels[nn]])
    return np.unique(labels, return_inverse=True)[1], float(np.sqrt(left * motion)), float(np.sqrt(motion))


def _domain_motion(X, labels, a, b):
    """Rigid motion of each domain from frame a to b"""
    out = []
    for c in range(labels.max() + 1):
        P, Q = X[a, labels == c], X[b, labels == c]
        R, t = _kabsch(P, Q)
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        n = w / max(np.linalg.norm(w), 1e-12)
        p = np.linalg.lstsq(np.eye(3) - R, t - (t @ n) * n, rcond=None)[0]
        centre = P.mean(0)
        out.append(dict(angle=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), axis=n,
                        pivot=p + ((centre - p) @ n) * n, shift=Q.mean(0) - centre,
                        disp=float(np.linalg.norm(Q - P, axis=-1).mean())))
    return out


def motion_arrows(X, labels, domains, masks, project, px_size, view, length, text_mm, mm_px, floor=0.3,
                  margin=0.016, pad=0.04, gap=0.7, min_angle=1.5):
    """Arrows for the rigid motion of ``domains`` since state 0, on every state:"""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    PX = masks[0].shape[0]
    margin, pad, gap = margin * PX, int(pad * PX), gap / mm_px
    full = _domain_motion(X, labels, 0, len(X) - 1)
    cur = [_domain_motion(X, labels, 0, i) for i in range(len(X))]
    curved = {c: full[c]["angle"] >= min_angle and abs(full[c]["axis"] @ view) >= 0.5 for c in domains}
    top_angle = max([cur[i][c]["angle"] for i in range(len(X)) for c in domains if curved[c]] or [1.0])
    top_shift = max([np.linalg.norm(cur[i][c]["shift"]) for i in range(len(X)) for c in domains if not curved[c]]
                    or [1.0])

    def dense(xy):
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        q = np.linspace(0.0, s[-1], max(2, int(s[-1] / 2.0) + 1))
        return np.stack([np.interp(q, s, xy[:, 0]), np.interp(q, s, xy[:, 1])], 1)

    def box(centre, wh):
        gx = np.linspace(centre[0] - wh[0] / 2, centre[0] + wh[0] / 2, int(wh[0] / 4) + 2)
        gy = np.linspace(centre[1] - wh[1] / 2, centre[1] + wh[1] / 2, int(wh[1] / 4) + 2)
        return np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)

    out = [[] for _ in X]
    for i in range(1, len(X)):
        blocked = distance_transform_edt(~masks[i]) <= margin
        placed = []

        def clear(pts, trees=(), apart=gap):
            ij = np.round(pts).astype(int)
            if not ((ij >= pad) & (ij < PX - pad)).all() or blocked[ij[:, 1], ij[:, 0]].any():
                return False
            return all(np.isinf(t.query(pts, distance_upper_bound=0.95 * apart)[0]).all() for t in trees)

        def place(c, xy, text, spots):
            # The arrow if it is clear, with its label at the first spot (point, direction away from it) that is;
            # other domains' marks stay further away, so a label reads with its own arrow
            xy_d = dense(xy)
            if not clear(xy_d, placed, 1.5 * gap):
                return False
            own, wh = cKDTree(xy_d), np.asarray(text_mm(text)) / mm_px
            for q, d in spots:
                d = d / max(np.linalg.norm(d), 1e-9)
                centre = q + d * (gap + abs(d[0]) * wh[0] / 2 + abs(d[1]) * wh[1] / 2)
                pts = box(centre, wh)
                if clear(pts, [own]) and clear(pts, placed, 1.5 * gap):
                    out[i].append(dict(domain=c, xy=xy, label=text, label_xy=centre, label_wh=wh))
                    placed.extend([own, cKDTree(pts)])
                    return True
            return False

        centre = project(X[i].mean(0))[0]
        for c in sorted(domains, key=lambda c: -full[c]["disp"]):
            sel = labels == c
            disp = np.linalg.norm(X[-1, sel] - X[0, sel], axis=-1)
            anchor = X[i, sel][disp >= np.percentile(disp, 90)].mean(0)
            now = cur[i][c]
            if curved[c]:
                n, p = full[c]["axis"], full[c]["pivot"]
                u = (anchor - p) - ((anchor - p) @ n) * n
                r0 = np.linalg.norm(u)
                u /= r0
                w = ((np.sign(now["axis"] @ n) if now["angle"] > 0.2 else 1.0) or 1.0) * np.cross(n, u)
                h = (anchor - p) @ n
                c2 = project(p + h * n)[0]
                # Outwards until it fits, shorter if it never does, left out if it still does not
                for shrink in (1.0, 0.6, 0.35):
                    for r in np.arange(r0, r0 + 0.4 * PX * px_size, 2 * px_size):
                        span = np.clip(shrink * length * max(now["angle"] / top_angle, floor) * px_size / r,
                                       np.radians(4), np.radians(70))
                        phi = np.linspace(-span / 2, span / 2, 60)
                        xy = project(p + h * n + r * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * w))
                        mid = xy[len(xy) // 2]
                        spots = [(mid, mid - c2), (xy[0], xy[0] - c2), (xy[-1], xy[-1] - c2), (xy[0], xy[0] - xy[1]),
                                 (xy[-1], xy[-1] - xy[-2]), (mid, c2 - mid)]
                        if place(c, xy, f"{now['angle']:.1f}°", spots):
                            break
                    else:
                        continue
                    break
            else:
                g = project(anchor)[0]
                o = (g - centre) / max(np.linalg.norm(g - centre), 1e-9)
                d2 = project(X[0, sel].mean(0) + now["shift"])[0] - project(X[0, sel].mean(0))[0]
                d2 /= max(np.linalg.norm(d2), 1e-9)
                side = np.array([-d2[1], d2[0]])
                side *= np.sign(side @ o) if abs(side @ o) > 1e-3 else np.sign(side[0]) or 1.0
                size = length * max(np.linalg.norm(now["shift"]) / top_shift, floor)
                text = f"{np.linalg.norm(now['shift']):.1f} Å"
                # Nearest clear spot beyond the domain or beside it; shorter if none, left out if it never fits
                done = False
                for shrink in (1.0, 0.6, 0.35):
                    seg = np.linspace(-0.5, 0.5, 30)[:, None] * shrink * size * d2
                    for lam in np.arange(0, PX, 4):
                        for direction in (o, side, -side):
                            xy = g + lam * direction + seg
                            mid = xy.mean(0)
                            if place(c, xy, text, [(mid, side), (mid, -side), (xy[0], -d2), (xy[-1], d2)]):
                                done = True
                                break
                        if done:
                            break
                    if done:
                        break
    return out


def plot_path_states(model, cryopath, path_features, energy, uncertainty, stops, filename, n_states=7,
                     view=None, level=None, coverage=0.75, batch_size=8, show=False):
    import jax
    import pyvista as pv
    import matplotlib.pyplot as plt
    from PIL import Image
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath
    from scipy.ndimage import label
    from scipy.spatial import cKDTree
    from hax.utils.cryopath import decode_gaussians

    sr, xsize = float(model.sr), int(model.xsize)
    upsample = max(1, round(200 / xsize))
    lat_K, s_K, e_K, labels_K, s_nodes = path_frames(cryopath, path_features, energy, stops, n_states, pause=0)
    lat_D = path_frames(cryopath, path_features, energy, stops, 120, pause=0)[0]

    @nnx.jit
    def gaussians_fn(model, z):
        coords, values = decode_gaussians(model, z)
        return coords + 0.5 * model.xsize, values

    @nnx.jit
    def volume_fn(model, z):
        vol = model.decode_volume(z)
        if upsample > 1:
            vol = jax.image.resize(vol, vol.shape[:1] + tuple(upsample * n for n in vol.shape[1:]), "cubic")
        return vol

    def gaussians(z):
        c, v = zip(*[[np.asarray(o) for o in gaussians_fn(model, z[i:i + batch_size])]
                     for i in range(0, len(z), batch_size)])
        return np.concatenate(c) * sr, np.abs(np.concatenate(v))

    print(f"{bcolors.OKCYAN}\n###### States figure: decoding {n_states} maps along the path... ######")
    X_K, amp_K = gaussians(lat_K)
    X_D, amp_D = gaussians(lat_D)
    vols = [np.asarray(volume_fn(model, z[None]))[0] for z in lat_K]
    view, up, _ = auto_camera(X_D, amp_D.mean(0) + 1e-12, view=view)
    if level is None:
        level = auto_level(vols, X_K / sr, amp_K, X_D.mean(0) / sr, upsample, coverage=coverage)

    # Orthographic camera fitted to every frame, with room around the map for the arrows
    PX, DPI = 2000, 600
    pts = X_D.reshape(-1, 3)
    right = np.cross(up, view)
    lo, hi = np.percentile(pts @ np.stack([right, up], 1), [0.1, 99.9], axis=0)
    centre = pts.mean(0)
    focal = centre + right * ((lo[0] + hi[0]) / 2 - centre @ right) + up * ((lo[1] + hi[1]) / 2 - centre @ up)
    scale = 1.45 * (0.5 * float((hi - lo).max()) + 6.0 * sr)
    px_size = 2.0 * scale / PX

    def project(P):
        P = np.atleast_2d(P) - focal
        return np.stack([PX / 2 + P @ right / px_size, PX / 2 - P @ up / px_size], 1)

    def render(vol, colour):
        # Drop dust: pieces under 0.2 % of the volume inside the surface
        pieces, n = label(vol > level)
        if n > 1:
            size = np.bincount(pieces.ravel())
            dust = size < 0.002 * size[1:].sum()
            dust[0] = False
            vol = np.where(dust[pieces], vol.min(), vol)
        pl = pv.Plotter(off_screen=True, window_size=(PX, PX))
        pl.set_background(THEME["bg"])
        pl.enable_anti_aliasing("ssaa")
        grid = pv.ImageData(dimensions=vol.shape[::-1], spacing=(sr / upsample,) * 3,
                            origin=(sr * (0.5 / upsample - 0.5),) * 3)
        grid.point_data["density"] = vol.ravel()
        surf = grid.contour([level], scalars="density", method="flying_edges", compute_normals=True)
        if surf.n_points > 0:
            surf["rgb"] = (255 * np.clip(colour(surf.points), 0, 1)).astype(np.uint8)
            pl.add_mesh(surf, scalars="rgb", rgb=True, interpolation="gouraud", specular=0.25, specular_power=20,
                        ambient=0.15, diffuse=0.85, silhouette=dict(color="#4a4f57", line_width=1.5 * PX / 1200))
        pl.camera.focal_point = focal
        pl.camera.position = focal + view * 4.0 * float(np.ptp(pts, axis=0).max())
        pl.camera.up = up
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = scale
        pl.reset_camera_clipping_range()
        try:
            pl.enable_ssao(radius=4.0 * sr, bias=0.5, kernel_size=128)
        except Exception:
            pass
        img = np.asarray(pl.screenshot(transparent_background=True, return_img=True))
        pl.close()
        return img

    def smooth(i, points, values):
        # Gaussian-weighted average over the nearest Gaussians of state i
        dist, idx = cKDTree(X_K[i]).query(points, k=6, workers=-1)
        w = np.exp(-0.5 * (dist / (1.5 * sr)) ** 2) + 1e-12
        return (values[idx] * w[..., None]).sum(1) / w.sum(1)[:, None]

    motion_cmap = LinearSegmentedColormap.from_list("motion", ["#d4d6da", "#e9d3a6", "#f0a35e", "#d9584a", "#8e2251"])
    disp = np.linalg.norm(X_K - X_K[:1], axis=-1)
    clim = max(float(np.percentile(disp[1:], 99.5)), 1e-6)
    print(f"{bcolors.OKCYAN}\n###### States figure: rendering... ######")
    img_b = [render(vol, lambda p, i=i: motion_cmap(smooth(i, p, disp[i][:, None])[:, 0] / clim)[:, :3])
             for i, vol in enumerate(vols)]

    tints = np.array([to_rgb(c) for c in ("#8fb0dd", "#e8bf6a", "#7db89c", "#b48cc4", "#d98a7a", "#8fb0b8")])
    domains, worst, rms = rigid_domains(X_D, amp_D.mean(0))
    img_c = arrows = None
    if domains is None:
        print(f"{bcolors.WARNING}States figure: no rigid domains (the best set leaves {worst:.2g} of {rms:.2g} A RMS "
              f"motion unexplained), so panel c is left out{bcolors.ENDC}")
    else:
        full = _domain_motion(X_K, domains, 0, n_states - 1)
        moving = [c for c in range(len(full)) if full[c]["disp"] >= 0.3 * max(m["disp"] for m in full)]
        colours = np.array([tints[c % len(tints)] if c in moving else to_rgb("#d4d6da") for c in range(len(full))])
        img_c = [render(vol, lambda p, i=i: smooth(i, p, colours[domains])) for i, vol in enumerate(vols)]
        print(f"States figure: {len(full)} rigid domains leave {worst:.2g} of {rms:.2g} A RMS motion unexplained")

    # Colours from the theme
    fg, bg = np.array(to_rgb(THEME["fg"])), np.array(to_rgb(THEME["bg"]))
    ink, muted, guide = THEME["fg"], tuple(0.65 * fg + 0.35 * bg), "#9aa3ad"
    band = "#5b6f87" if THEME["dark"] else "#b9c6d6"

    def arrow_colour(c):
        t = tints[c % len(tints)]
        return tuple(t + 0.3 * (1.0 - t)) if THEME["dark"] else tuple(0.55 * t)

    def bbox(imgs, extra=()):
        a = np.max([im[..., 3] for im in imgs], 0) > 5
        rows, cols = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
        xs, ys = [cols[0], cols[-1]], [rows[0], rows[-1]]
        for x in extra:
            xs += [x[:, 0].min(), x[:, 0].max()]
            ys += [x[:, 1].min(), x[:, 1].max()]
        return min(xs), max(xs), min(ys), max(ys)

    # Layout (mm): K columns over the width, the profile axis from the first to the last column centre
    W, x0, x1 = 183.0, 6.0, 180.0
    w = (x1 - x0) / n_states
    bx = bbox(img_b)
    bx = (bx[0] - PX // 200, bx[1] + PX // 200, bx[2] - PX // 200, bx[3] + PX // 200)
    aspect = (bx[3] - bx[2]) / (bx[1] - bx[0])
    h_b = min(w * aspect, 30.0)
    mm_px = h_b / (bx[3] - bx[2])
    top, H_prof, gap = 6.0, 42.0, 10.0
    y_b = top + H_prof + gap
    H = y_b + h_b + 16.0
    installed = {f.name for f in fontManager.ttflist}
    fonts = [f for f in ("Arial", "Helvetica", "Liberation Sans") if f in installed] + ["DejaVu Sans"]
    if img_c is not None:
        def text_mm(s):
            e = TextPath((0, 0), s, prop=FontProperties(family=fonts, weight="bold", size=5.5)).get_extents()
            return e.width * 25.4 / 72, e.height * 25.4 / 72

        # Labels are sized for the scale of c, which shrinks when the arrows widen it
        masks, mm_c = [im[..., 3] > 5 for im in img_c], mm_px
        for _ in range(3):
            arrows = motion_arrows(X_K, domains, moving, masks, project, px_size, view, 0.32 * PX, text_mm, mm_c)
            marks = [g["xy"] for gl in arrows for g in gl] + \
                    [np.stack([g["label_xy"] - g["label_wh"] / 2, g["label_xy"] + g["label_wh"] / 2])
                     for gl in arrows for g in gl]
            cx = bbox(img_c, marks)
            cx = (cx[0] - 0.024 * PX, cx[1] + 0.024 * PX, cx[2] - 0.018 * PX, cx[3] + 0.018 * PX)
            f = min(1.0, 0.98 * w / ((cx[1] - cx[0]) * mm_px))
            if f * mm_px > 0.97 * mm_c:
                break
            mm_c = f * mm_px
        w_c, h_c = (cx[1] - cx[0]) * mm_px * f, (cx[3] - cx[2]) * mm_px * f
        y_c = H + 1.0
        H = y_c + h_c + 10.5

    def show(ax, img, crop, w_mm, h_mm):
        # Resampled here to the output pixels with premultiplied alpha: matplotlib filters straight alpha, which
        # rings into a halo at the map's edge
        cx0, cx1, cy0, cy1 = crop
        a0, a1, b0, b1 = max(int(cx0), 0), min(int(np.ceil(cx1)), PX), max(int(cy0), 0), min(int(np.ceil(cy1)), PX)
        size = (max(1, round((a1 - a0) / (cx1 - cx0) * w_mm / 25.4 * DPI)),
                max(1, round((b1 - b0) / (cy1 - cy0) * h_mm / 25.4 * DPI)))
        im = Image.fromarray(img[b0:b1, a0:a1]).convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
        ax.imshow(np.asarray(im), extent=(a0, a1, b1, b0), interpolation="none")
        ax.set_xlim(cx0, cx1)
        ax.set_ylim(cy1, cy0)
        ax.set_axis_off()

    rc = {"font.family": "sans-serif", "font.sans-serif": fonts,
          "font.size": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelsize": 6.5, "xtick.labelsize": 6,
          "ytick.labelsize": 6, "pdf.fonttype": 42}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))

        def box(x, y, bw, bh):
            return [x / W, 1 - (y + bh) / H, bw / W, bh / H]

        def text(x, y, s, **kw):
            fig.text(x / W, 1 - y / H, s, **kw)

        # a: profile
        x_nodes, x_K = s_nodes / s_nodes[-1], s_K / s_nodes[-1]
        U_K = np.interp(s_K, s_nodes, uncertainty)
        ax = fig.add_axes(box(x0 + w / 2, top, (n_states - 1) * w, H_prof))
        ax.fill_between(x_nodes, energy - uncertainty, energy + uncertainty, color=band, lw=0, alpha=0.7,
                        label="k-NN estimation error")
        ax.plot(x_nodes, energy, "-", color=ink, lw=1.0, label="free energy along the path")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        e_lo, e_hi = float((energy - uncertainty).min()), float((energy + uncertainty).max())
        ax.set_ylim(e_lo - 0.2 * (e_hi - e_lo), e_hi + 0.22 * (e_hi - e_lo))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Free energy ($k_\\mathrm{B}T$)")
        ax.set_xlabel("Path progress (normalized arc length)", labelpad=2)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=5.5,
                  handlelength=1.6, borderaxespad=0.2, columnspacing=1.5)
        stop_pos, stop_names = list(stops[0]), list(stops[1])
        for j, (p, name) in enumerate(zip(stop_pos, stop_names)):
            if 0 < j < len(stop_pos) - 1:
                ax.plot([x_nodes[p]], [energy[p]], marker=7, ms=4, color=ink, zorder=4)
            ax.annotate(name, (x_nodes[p], energy[p] - uncertainty[p]), textcoords="offset points", xytext=(0, -4),
                        ha="left" if j == 0 else "right" if j == len(stop_pos) - 1 else "center", va="top",
                        fontsize=6, fontweight="bold", color=ink)
        for a, b in zip(stop_pos[:-1], stop_pos[1:]):
            t = a + int(np.argmax(energy[a:b + 1]))
            if a < t < b:
                # Height above the floor of the leg's starting basin, drawn so the reference is visible
                r = a + int(np.argmin(energy[a:t + 1]))
                ax.plot([x_nodes[r], x_nodes[t]], [energy[r]] * 2, color=guide, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
                ax.annotate("", (x_nodes[t], energy[t]), (x_nodes[t], energy[r]), zorder=2,
                            arrowprops=dict(arrowstyle="<->,head_length=0.25,head_width=0.12", lw=0.5, color=muted,
                                            shrinkA=0, shrinkB=0))
                ax.annotate(f"‡  {energy[t] - energy[r]:.1f} ± {np.hypot(uncertainty[t], uncertainty[r]):.1f} "
                            f"$k_\\mathrm{{B}}T$", (x_nodes[t], energy[t] + uncertainty[t]), textcoords="offset points",
                            xytext=(0, 3), ha="center", va="bottom", fontsize=5.5, color=ink)
        for i in range(n_states):
            ax.plot([x_K[i]] * 2, [ax.get_ylim()[0], e_K[i]], color=guide, lw=0.4, ls=(0, (1.5, 1.5)), zorder=1)
            ax.plot([x_K[i]], [e_K[i]], "o", ms=8.8, mfc=THEME["bg"], mec=ink, mew=0.6, zorder=5, clip_on=False)
            ax.text(x_K[i], e_K[i], str(i + 1), ha="center", va="center", fontsize=5, color=ink, zorder=6,
                    fontweight="bold")
        text(1.0, 2.0, "a", fontsize=8, fontweight="bold", va="top")

        # b: maps coloured by displacement from state 1
        w_b = h_b / aspect
        for i in range(n_states):
            cx_mm = x0 + (i + 0.5) * w
            iax = fig.add_axes(box(cx_mm - w_b / 2, y_b, w_b, h_b))
            show(iax, img_b[i], bx, w_b, h_b)
            text(cx_mm, y_b + h_b + 2.2, str(i + 1), ha="center", va="center", fontsize=6, fontweight="bold",
                 color=ink)
            sub = f"{e_K[i]:.1f} ± {U_K[i]:.1f} $k_\\mathrm{{B}}T$"
            text(cx_mm, y_b + h_b + 5.0, sub if "->" in labels_K[i] else f"{labels_K[i]}  ·  {sub}", ha="center",
                 va="center", fontsize=5.5, color=muted)
        bar = 20.0 if (bx[1] - bx[0]) * px_size > 60 else 10.0
        bar_x, bar_y = x0 + 0.5 * (w - w_b) + 1.0, y_b + h_b + 9.5
        fig.add_artist(plt.Line2D([bar_x / W, (bar_x + bar / px_size * mm_px) / W], [1 - bar_y / H] * 2, color=ink,
                                  lw=1.2, solid_capstyle="butt"))
        text(bar_x + bar / px_size * mm_px / 2, bar_y + 1.8, f"{bar:g} Å", ha="center", va="top", fontsize=5.5,
             color=ink)
        cax = fig.add_axes(box(x1 - 42.0, y_b + h_b + 9.0, 38.0, 1.6))
        cb = fig.colorbar(ScalarMappable(Normalize(0, clim), motion_cmap), cax=cax, orientation="horizontal",
                          extend="max")
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(length=1.5, width=0.4, labelsize=5.5, pad=1)
        cb.set_label("Displacement from state 1 (Å)", fontsize=6, labelpad=1.5)
        text(1.0, y_b - 2.0, "b", fontsize=8, fontweight="bold", va="top")

        # c: rigid domains and their motion since state 1
        if img_c is not None:
            for i in range(n_states):
                iax = fig.add_axes(box(x0 + (i + 0.5) * w - w_c / 2, y_c, w_c, h_c))
                show(iax, img_c[i], cx, w_c, h_c)
                for g in arrows[i]:
                    colour = arrow_colour(g["domain"])
                    iax.add_patch(FancyArrowPatch(path=Path(g["xy"]), arrowstyle="-|>,head_length=0.55,head_width=0.3",
                                                  mutation_scale=6, lw=1.0, color=colour, capstyle="round"))
                    iax.text(*g["label_xy"], g["label"], ha="center", va="center", fontsize=5.5, color=colour,
                             fontweight="bold")
            text(x0 + 0.5 * w, y_c + h_c + 1.5, "reference", ha="center", va="top", fontsize=5.5, color=muted)
            text(x0 + w, y_c + h_c + 1.5,
                 f"Rigid domains tinted: {len(full)} domains leave {worst:.1f} of {rms:.1f} Å RMS motion unexplained; "
                 f"grey domains move under 30 % of the most mobile.\nArrows: rigid motion of each domain since "
                 f"state 1, curved for a rotation (label: angle), straight for a shift (label: distance).\nArrow "
                 f"length grows with the motion but is not to scale.", ha="left", va="top", fontsize=5.5, color=muted,
                 linespacing=1.4)
            text(1.0, y_c + 1.0, "c", fontsize=8, fontweight="bold", va="top")

        fig.savefig(filename + ".png", dpi=DPI)
        fig.savefig(filename + ".pdf", dpi=DPI)
    print(f"states figure written to {filename}.png/.pdf ({W:.0f} x {H:.0f} mm)")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _tqdm_steps(n, step):
    return tqdm(range(0, n, step), file=sys.stdout, ascii=" >=", colour="green",
                bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")


def time_planner(fn, repeats=5, **kwargs):
    t0 = time.perf_counter()
    result = fn(**kwargs)
    compile_time = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(**kwargs)
        times.append(time.perf_counter() - t0)
    return result, times, compile_time


def main():
    import argparse
    from hax.cli import common_args as ca

    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", required=True, type=str,
                        help="Folder of the trained network (HetSIREN or Zernike3Deep), or the run folder that "
                             "contains it")
    ca.add_output_path(parser, help=f"Folder for the results: the CryoPath checkpoint "
                                    f"({bcolors.ITALIC}CryoPath{bcolors.ENDC}, reused when present), the latents, "
                                    f"the path, the figures and the movie")
    ca.add_md(parser, required=False, help=f"Xmipp/Relion metadata file with the particles. Their latents are "
                                           f"predicted with the network unless {bcolors.ITALIC}--latents_file"
                                           f"{bcolors.ENDC} is given")
    parser.add_argument("--latents_file", type=str, default=None,
                        help=f"Latent vectors of the particles ({bcolors.ITALIC}.npy{bcolors.ENDC} or "
                             f"{bcolors.ITALIC}.txt{bcolors.ENDC}), instead of predicting them from "
                             f"{bcolors.ITALIC}--md{bcolors.ENDC}")
    parser.add_argument("--batch_size", type=int, default=64, help="Images per batch when predicting the latents")
    ca.add_load_images_to_ram(parser)
    ca.add_ssd_scratch_folder(parser)
    parser.add_argument("--k", type=int, default=100,
                        help="Neighbours of the k-NN free energy. Keep k at about 1%% of the particles or "
                             "below: larger values smooth the barriers away")
    parser.add_argument("--space", type=str, default="features", choices=("features", "latent"),
                        help="where energies and paths are computed: decoded Gaussian features (PCA), or the latent "
                             "space measured with the decoder's metric (same structural distance, no stored "
                             "features: faster and lighter on large datasets)")
    parser.add_argument("--path_plan", type=str, default="fmt", choices=("trrt", "fmt"),
                        help="path planner: FMT (graph search) or T-RRT (sampling)")
    parser.add_argument("--n_samples", type=int, default=1_000_000,
                        help="feature-space samples of the FMT graph (lower it to save time or memory)")
    parser.add_argument("--benchmark", action="store_true", help="time the planner: one compile run + repeats")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs when --benchmark is set")
    parser.add_argument("--n_basins", type=int, default=2, help="basins to connect (> 2 needs --path_plan fmt)")
    parser.add_argument("--weight", type=str, default="barrier", choices=("barrier", "cost"),
                        help="basin tree weight when n_basins > 2")
    parser.add_argument("--visit_once", action="store_true",
                        help="visit each basin once (exact order) instead of walking the basin tree")
    parser.add_argument("--movie", action="store_true",
                        help="write path_movie.mp4 with the maps along the path to the output folder")
    parser.add_argument("--movie_frames", type=int, default=150, help="frames along the path (plus pauses at basins)")
    parser.add_argument("--movie_level", type=float, default=None,
                        help="isosurface level (default: auto, see --movie_coverage)")
    parser.add_argument("--movie_height", type=int, default=1080, help="movie height in pixels (width follows)")
    parser.add_argument("--movie_landscape", action="store_true",
                        help="add the free energy on the plane of the path in CryoPath space, with the progress "
                             "along the path, to the movie")
    parser.add_argument("--movie_upsample", type=int, default=2,
                        help="upsampling of the maps before contouring (1 to disable, about 3x faster)")
    parser.add_argument("--movie_view", type=str, default=None, choices=("x", "y", "z", "-x", "-y", "-z"),
                        help="camera on this axis looking at the map, e.g. z for a top view (default: auto)")
    parser.add_argument("--movie_coverage", type=float, default=0.75,
                        help="auto level: fraction of the mass of every region inside the surface "
                             "(lower = more detail)")
    parser.add_argument("--path_states", type=int, default=0, metavar="K",
                        help="decode K maps equally spaced along the path (ends included) and save them, with their "
                             "latents and energies, to path_states/ in the output folder")
    parser.add_argument("--states_figure", action="store_true",
                        help="write path_states_figure.png/.pdf: the energy profile over maps decoded at equal steps "
                             "along the path, coloured by displacement from the first, and the same maps tinted by "
                             "rigid domain with arrows for each domain's motion (camera and level as the movie)")
    parser.add_argument("--states_figure_maps", type=int, default=7,
                        help="maps in the states figure (5-9 fit its 183 mm width)")
    parser.add_argument("--basins", type=str, default="kmeans", choices=("kmeans", "minima", "auto"),
                        help="basin choice: deepest point of each k-means cluster, the deepest energy minima "
                             "at least --min_separation apart, or as many basins as the landscape holds (auto, "
                             "see --persistence; --n_basins is ignored)")
    parser.add_argument("--persistence", type=float, default=1.0,
                        help="depth (kT) a basin needs below its lowest col to a deeper basin to be kept; "
                             "shallower ones are merged into it (--basins auto)")
    parser.add_argument("--max_basin_energy", type=float, default=3.0,
                        help="basins whose bottom is more than this (kT) above the deepest one are merged into a "
                             "neighbour; 3 kT is 5 %% of the peak density (--basins auto)")
    parser.add_argument("--select_energy", type=float, nargs="+", default=None,
                        help="write the particles of each basin within these energies (kT) of its bottom, e.g. "
                             "1 2 3 (--basins kmeans or auto)")
    parser.add_argument("--min_separation", type=float, default=None,
                        help="feature-space distance between basins (--basins minima; default 10 %% of the "
                             "feature-space extent)")
    parser.add_argument("--theme", type=str, default="light", choices=("light", "dark"),
                        help="colours of the figures and movies: light, or dark to match the dark mode of the hax docs")
    parser.add_argument("--landscape_pcs", type=int, nargs=2, default=[1, 2], metavar=("X", "Y"),
                        help="principal components of the latent space on the axes of the latent landscape of the "
                             "summary figure, e.g. 1 3")
    parser.add_argument("--refine", action="store_true",
                        help="refine the path to a minimum free energy path and plot the effect")
    parser.add_argument("--show", action="store_true",
                        help="also open the figures in interactive windows (they are always saved)")
    args = ca.parse_with_config(parser)
    if args.select_energy is not None and args.basins == "minima":
        parser.error("--select_energy needs --basins kmeans or auto (--basins minima assigns no particles)")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    from sklearn.cluster import MiniBatchKMeans
    from hax.checkpointer.nn_checkpointer import NeuralNetworkCheckpointer
    from hax.utils.cryopath import CryoPath, decode_gaussians

    set_theme(args.theme)
    output_path = args.output_path
    os.makedirs(output_path, exist_ok=True)

    # Load the network: the folder given, or the network folder inside a run
    model_dir = next((os.path.join(args.reload, name) for name in ("HetSIREN", "Zernike3Deep")
                      if os.path.isdir(os.path.join(args.reload, name))), args.reload)
    model = NeuralNetworkCheckpointer.load(model_dir)
    model.eval()

    # Latents: given, saved by a previous run, or predicted from the particles
    latents_path = os.path.join(output_path, "latents.npy")
    if args.latents_file is not None:
        latent_space = (np.loadtxt(args.latents_file) if args.latents_file.endswith(".txt")
                        else np.load(args.latents_file)).astype(np.float32)
    elif os.path.isfile(latents_path):
        print(f"Reusing the latents in {latents_path}")
        latent_space = np.load(latents_path)
    elif args.md is not None:
        latent_space = predict_latent_space(model, args.md, batch_size=args.batch_size,
                                            load_images_to_ram=args.load_images_to_ram,
                                            scratch_folder=args.ssd_scratch_folder)
        np.save(latents_path, latent_space)
    else:
        parser.error("give --md (latents predicted with the network) or --latents_file")
    if not 1 <= min(args.landscape_pcs) <= max(args.landscape_pcs) <= latent_space.shape[1]:
        parser.error(f"--landscape_pcs must be between 1 and the latent dimension ({latent_space.shape[1]})")

    ### DEBUG ###
    import time
    start = time.perf_counter()

    # Path finder initialization
    graphdef, state = nnx.split(model)
    save_path = os.path.join(output_path, "CryoPath")
    if not os.path.exists(os.path.join(save_path, "checkpoints")):
        # CryoPath tracks up to 2000 Gaussians and cannot take more than the network has
        n_gaussians = decode_gaussians(model, latent_space[:1])[0].shape[1]
        cryopath = CryoPath(lat_dim=latent_space.shape[1], k=args.k, max_points=min(2000, n_gaussians),
                            space=args.space, rngs=nnx.Rngs(random.randint(0, 2 ** 32 - 1)))
        cryopath.attach_model(graphdef, state, latent_space=latent_space)
        cryopath.prepare_free_energy_function(log_dir=os.path.join(output_path, "logs_energy"))
        NeuralNetworkCheckpointer.save(cryopath, save_path)
    else:
        print(f"{bcolors.WARNING}Reusing the CryoPath in {save_path}: --k, --space, --energy and the other energy "
              f"options are those it was trained with (use a new --output_path to change them){bcolors.ENDC}")
        cryopath = NeuralNetworkCheckpointer.load(save_path)
        cryopath.attach_model(graphdef, state, latent_space=latent_space)

    # Evaluate the energies
    energies = compute_energies_batched(cryopath, latent_space, batch_size=1024)

    # Path planning init and goal
    n_basins = args.n_basins
    if args.basins == "kmeans":
        labels = MiniBatchKMeans(n_clusters=n_basins, n_init=3, batch_size=4096).fit(latent_space).labels_
        basin_idx, basin_energies, basin_labels = cryopath.find_basins(labels=labels, smooth=True)
    elif args.basins == "auto":
        labels, basin_idx = cryopath.watershed_basins(persistence=args.persistence,
                                                      max_energy=args.max_basin_energy)
        if len(basin_idx) < 2:
            raise RuntimeError("only one basin found: lower --persistence or raise --max_basin_energy")
        basin_energies, basin_labels = cryopath.feature_energies()[basin_idx], np.arange(len(basin_idx))
        n_basins = len(basin_idx)
    else:
        # Deepest energy minima at least min_separation apart in feature space
        basin_idx, basin_energies, basin_labels = cryopath.find_basins(n_basins=n_basins,
                                                                          min_separation=args.min_separation,
                                                                          smooth=True)
        if len(basin_idx) < 2:
            raise RuntimeError("fewer than two energy minima found: lower --min_separation")
        n_basins = len(basin_idx)
    basin_names = [f"B{i}" for i in range(len(basin_idx))]
    print(f"basins: particles {basin_idx} (clouds {basin_labels}), raw feature energies {basin_energies}")

    # Particles of each basin within the given energies of its bottom (feature-head energy, in kT)
    if args.select_energy is not None:
        basin = np.full(len(latent_space), -1)
        for b, lab in enumerate(basin_labels):
            basin[labels == lab] = b
        E_feat = cryopath.feature_energies()
        excess = E_feat - E_feat[basin_idx][basin]
        np.savez(os.path.join(output_path, "basin_particles.npz"), basin=basin, energy_above_bottom=excess,
                 basin_names=np.array(basin_names))
        for b, name in enumerate(basin_names):
            print(f"{name}: {int(np.sum(basin == b))} particles | " + " | ".join(
                f"{int(np.sum((basin == b) & (excess <= t)))} within {t:g} kT" for t in args.select_energy))
        if args.md is not None:
            from xmipp_metadata.metadata import XmippMetaData
            md = XmippMetaData(args.md)
            if len(md) != len(latent_space):
                raise ValueError(f"--md has {len(md)} particles but there are {len(latent_space)} latents")
            ext = os.path.splitext(args.md)[1]
            md[:, "basin"], md[:, "basin_energy"] = basin, excess
            md.write(os.path.join(output_path, "basin_particles" + ext), updateImagePaths=True)
            # Image paths are now relative to the output folder, so the subsets are written as they are
            table = md.table
            for b, name in enumerate(basin_names):
                for t in args.select_energy:
                    md.table = table[(basin == b) & (excess <= t)]
                    md.write(os.path.join(output_path, f"particles_{name}_{t:g}kT{ext}"))

    # Planner selection: one function and its settings per method
    planner_names = {"trrt": "T-RRT", "fmt": "FMT"}
    planner_name = planner_names.get(args.path_plan)
    endpoints = dict(latent_init=latent_space[basin_idx[0]], latent_goal=latent_space[basin_idx[1]])
    if n_basins > 2:
        if args.path_plan != "fmt":
            raise ValueError("More than two basins is only supported with --path_plan fmt")
        planner = cryopath.plan_fmt_multi
        planner_kwargs = dict(latents=latent_space[basin_idx], weight=args.weight, visit_once=args.visit_once,
                              n_samples=args.n_samples)
        planner_name = f"FMT, {n_basins} basins ({'visit once' if args.visit_once else 'tree walk'}, {args.weight})"
    elif args.path_plan == "trrt":
        planner = cryopath.plan_trrt
        planner_kwargs = dict(**endpoints, batch=128, step=None, max_T_step=4, T_rate=0.01, T0=1.,
                              adaptive_bounding_box=True, box_margin=2.0, max_iters=200000, max_nodes=200000)
    else:
        planner = cryopath.plan_fmt
        planner_kwargs = dict(**endpoints, n_samples=args.n_samples, tau_percentile=99.)
    if args.refine:
        planner_kwargs["refine"] = True
        planner_name += " + string refinement"
    planner_name += f", {cryopath.config['space']} space"
    if args.basins != "kmeans":
        planner_name += ", basins from energy minima"

    if args.benchmark:
        # First call compiles the jitted search; the timed repeats measure the search itself. T-RRT is
        # stochastic, so median and spread are reported; the last run is the one plotted below
        (path, energy, cumulative, info), times, compile_time = time_planner(planner, repeats=args.repeats,
                                                                             **planner_kwargs)
        print(f"{bcolors.OKCYAN}\n###### {planner_name} timing ({args.repeats} runs) ######")
        print(f"first call (incl. compilation): {compile_time:.2f} s")
        print(f"median {np.median(times):.2f} s | min {np.min(times):.2f} s | max {np.max(times):.2f} s "
              f"| nodes {info['nodes']} | path nodes {len(info['path_features'])}")
    else:
        path, energy, cumulative, info = planner(**planner_kwargs)

    ### DEBUG ###
    elapsed = time.perf_counter() - start
    print(f"Took {elapsed:.3f} s")

    stops = None
    if n_basins > 2:
        stops = (info["stop_pos"], [basin_names[s] for s in info["stops"]])
        print(f"{bcolors.OKCYAN}\n###### Basin tree ({args.weight}) ######")
        for i, j, w in info["tree"]:
            print(f"{basin_names[i]} - {basin_names[j]}: {w:.4g}")
        print(f"route: {' -> '.join(stops[1])}")
        print(f"route {args.weight} {info['route_weight']:.4g} | tree {args.weight} (lower bound) "
              f"{info['tree_weight']:.4g} | integrated cost along route {cumulative[-1]:.4g}")

    # Deepest point (particles or path) at 0 in the plots
    shift = min(float(cryopath.feature_energies().min()) - info["energy_floor"], float(energy.min()))
    energy, info["energy_floor"] = energy - shift, info["energy_floor"] + shift
    print(f"path energy max - min {energy.max() - energy.min():.3g}")

    # Path and profiles: the latents can be decoded with decode_states_from_latents
    path_features = np.asarray(info["path_features"])
    uncertainty, terms = cryopath.energy_uncertainty(path_features, terms=True)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_features, axis=0), axis=-1))])
    pos, names = stops if stops is not None else ([0, len(energy) - 1], basin_names[:2])
    print(f"{bcolors.OKCYAN}\n###### Energy uncertainty at the barrier tops (tangent plane) ######")
    for a, b, name_a, name_b in zip(pos[:-1], pos[1:], names[:-1], names[1:]):
        i = a + int(np.argmax(energy[a:b + 1]))
        if a < i < b:
            print(f"{name_a} -> {name_b}: node {i}, arc length {arc[i]:.3g}, E {energy[i]:.3g} | "
                  f"r_k {terms['r_k'][i]:.3g} | ΔE {terms['lap'][i]:.3g} | |∇E|² {terms['grad2'][i]:.3g} | "
                  f"bias {terms['bias'][i]:+.3g} | U {uncertainty[i]:.3g}")
    np.save(os.path.join(output_path, "path_latents.npy"), np.asarray(path, np.float32))
    np.save(os.path.join(output_path, "basin_latents.npy"), latent_space[basin_idx])
    np.savez(os.path.join(output_path, "path_profile.npz"), arc_length=arc, energy=np.asarray(energy),
             path_features=path_features, basin_names=np.array(basin_names),
             stops=np.asarray(stops[0] if stops is not None else [0, len(path_features) - 1]))

    if n_basins > 2:
        path_stops = (info["stop_pos"], stops[1], latent_space[basin_idx][info["stops"]])
    else:
        path_stops = ([0, len(info["path_features"]) - 1], basin_names[:2], latent_space[basin_idx[:2]])
    if args.path_states > 0:
        write_path_states(model, cryopath, info["path_features"], energy, uncertainty, path_stops,
                          os.path.join(output_path, "path_states"), args.path_states)
    if args.states_figure:
        plot_path_states(model, cryopath, info["path_features"], energy, uncertainty, path_stops,
                         os.path.join(output_path, "path_states_figure"), n_states=args.states_figure_maps,
                         view=args.movie_view, level=args.movie_level, coverage=args.movie_coverage, show=args.show)
    if args.movie:
        write_path_movie(model, cryopath, info["path_features"], energy, path_stops,
                         os.path.join(output_path, "path_movie.mp4"), n_frames=args.movie_frames,
                         level=args.movie_level, height=args.movie_height,
                         landscape=args.movie_landscape and cryopath.F.shape[1] >= 2,
                         upsample=args.movie_upsample, view=args.movie_view, coverage=args.movie_coverage,
                         energy_floor=info["energy_floor"], uncertainty=uncertainty)

    # Energy of the latent path nodes for colouring them (the latent head, same length as ``path``)
    path_energy_latent = np.asarray(cryopath.compute_free_energy_at(path))
    G_min = min(float(energies.min()), float(path_energy_latent.min()))
    energies, path_energy_latent = energies - G_min, path_energy_latent - G_min
    # Latent of the profile's top node (its nearest particle when the feature path has more nodes than ``path``)
    top = int(np.argmax(energy))
    barrier = path[top] if len(path) == len(energy) else latent_space[np.asarray(cryopath.feature_nn_idx_fn(
        np.ascontiguousarray(path_features[top:top + 1], np.float32)))[0, 0]]

    # Landscape + path and the energy profiles in one figure, titled by the planner
    plot_path_summary(latent_space, energies, path, path_energy_latent, energy, None, info["path_features"],
                      planner=planner_name, method="pca", basins=latent_space[basin_idx], basin_names=basin_names,
                      stops=stops, screenshot=os.path.join(output_path, "path_summary.png"),
                      show=args.show, pcs=args.landscape_pcs, barrier=barrier, cryopath=cryopath,
                      energy_floor=info["energy_floor"], uncertainty=uncertainty)

    if args.refine:
        ### DEBUG ###
        start = time.perf_counter()

        plot_path_refinement(cryopath, info, stops=stops,
                             screenshot=os.path.join(output_path, "path_refinement.png"), show=args.show)

        ### DEBUG ###
        elapsed = time.perf_counter() - start
        print(f"Refinement took {elapsed:.3f} s")

    print(f"{bcolors.OKGREEN}Results written to {output_path}{bcolors.ENDC}")

    ### DEBUG ####
    import jax
    stats = jax.devices()[0].memory_stats()
    print(f"Peak VRAM: {stats['peak_bytes_in_use'] / 2 ** 30:.2f} GiB")

    def nbytes(tree):
        return sum(x.nbytes for x in jax.tree.leaves(tree))

    print(f"CryoPath weights:   {nbytes(nnx.state(cryopath)) / 2 ** 20:.1f} MiB")
    print(f"CryoPath opt state: {nbytes(nnx.state(cryopath)) / 2 ** 20:.1f} MiB")
    print(f"HetSIREN weights:   {nbytes(nnx.state(model)) / 2 ** 20:.1f} MiB")
    print(f"HetSIREN opt state: {nbytes(nnx.state(model)) / 2 ** 20:.1f} MiB")


if __name__ == "__main__":
    main()
