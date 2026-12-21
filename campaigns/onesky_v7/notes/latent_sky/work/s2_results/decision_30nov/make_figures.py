"""Images of data, model and residual for a rendered fit (render_saved_fit.py), and where its atoms are.

Run (Pixi, test environment):
    python -I make_figures.py RENDER_DIR OUT_DIR
Writes one overview and one set of zooms per dumped exposure, and figures.json (what each shows).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy import ndimage

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
metrics = json.loads((src / "metrics.json").read_text())
by_root = {e["rootname"]: e for e in metrics["exposures"]}
figs = []
INK = "#52514e"


def block(a, f, fn=np.nanmean):
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return fn(a[:h, :w].reshape(h // f, f, w // f, f), axis=(1, 3))


def stretch(img, level, sig):
    return np.arcsinh((img - level) / (3.0 * sig))


for npz in sorted(src.glob("*.npz")):
    root = npz.stem
    m = by_root[root]
    z = np.load(npz, allow_pickle=False)
    y, mu, var, mask = z["y"].astype(float), z["mu"].astype(float), z["var"].astype(float), z["mask"]
    level = float(z["level"])
    sig = float(np.sqrt(np.median(var[mask])))
    pull = np.where(mask, (y - mu) / np.sqrt(var), np.nan)
    ax_xy, a_sig, a_pt, a_w = z["atom_xy"], z["atom_sigma_pix"], z["atom_is_point"], z["atom_weight"]
    h, w = y.shape
    inside = (ax_xy[:, 0] >= 0) & (ax_xy[:, 0] < w) & (ax_xy[:, 1] >= 0) & (ax_xy[:, 1] < h) & (a_w > 0)
    label = f"{m['instrument'].replace('_', ' ')} {m['filter']}, {'training' if m['split'] == 'train' else 'held-out'} exposure {root}"

    # ---- overview: whole detector, block means
    f = max(1, int(round(max(h, w) / 680)))
    yd = block(np.where(mask, y, np.nan), f)
    md = block(np.where(mask, mu, np.nan), f)
    pd = block(pull, f)
    vmax = float(np.nanpercentile(stretch(yd, level, sig), 99.9))
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.9))
    for ax, img, name, kw in (
        (axes[0], stretch(yd, level, sig), "data", dict(cmap="gray_r", vmin=-0.5, vmax=vmax)),
        (axes[1], stretch(md, level, sig), "model", dict(cmap="gray_r", vmin=-0.5, vmax=vmax)),
        (axes[2], pd, f"(data - model) / sigma, mean over {f} x {f} pixels", dict(cmap="RdBu_r", vmin=-3, vmax=3)),
    ):
        im = ax.imshow(img, origin="lower", interpolation="nearest", **kw)
        ax.set_title(name, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        if name.startswith("(data"):
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax = axes[3]
    ax.set_facecolor("#fcfcfb")
    ext = inside & ~a_pt
    pts = inside & a_pt
    ax.scatter(ax_xy[ext, 0], ax_xy[ext, 1], s=np.clip(a_sig[ext], 0.6, 40) ** 2 * 0.5, facecolors="none", edgecolors="#eb6834", linewidths=0.4, label=f"extended ({int(ext.sum()):,})")
    ax.scatter(ax_xy[pts, 0], ax_xy[pts, 1], s=1.2, color="#2a78d6", label=f"points ({int(pts.sum()):,})")
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("atoms of the fit on this detector", fontsize=10, color=INK)
    ax.legend(loc="upper right", fontsize=8, frameon=True, markerscale=3)
    fig.suptitle(f"{label}: reduced chi-square {m['red_chi2']:.1f} over {m['n']:,} pixels (1.00 expected)", fontsize=11)
    name = f"{root}_overview.png"
    fig.savefig(out / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    figs.append({"file": name, "root": root, "kind": "overview", "label": label})

    # ---- zooms at native resolution, chosen by a rule and not by eye
    half = 60 if w > 1500 else 40
    sm_pull2 = ndimage.uniform_filter(np.where(mask, np.nan_to_num(pull) ** 2, 0.0), size=2 * half)
    sm_mu = ndimage.uniform_filter(np.where(mask, mu - level, 0.0), size=2 * half)
    cover = ndimage.uniform_filter(mask.astype(float), size=2 * half)
    okc = cover > 0.9
    dens = np.zeros((h, w))
    np.add.at(dens, (np.clip(ax_xy[inside, 1].astype(int), 0, h - 1), np.clip(ax_xy[inside, 0].astype(int), 0, w - 1)), 1.0)
    sm_dens = ndimage.uniform_filter(dens, size=2 * half)

    def centre(score):
        s = np.where(okc, score, -np.inf)
        s[:half] = s[-half:] = -np.inf
        s[:, :half] = s[:, -half:] = -np.inf
        cy, cx = np.unravel_index(int(np.argmax(s)), s.shape)
        return int(cy), int(cx)

    picks = [
        ("where the squared residual is largest", centre(sm_pull2)),
        ("where the model is brightest", centre(sm_mu)),
        ("where the atoms are densest", centre(sm_dens)),
        ("where the model is faintest", centre(-sm_mu)),
    ]
    fig, axes = plt.subplots(len(picks), 3, figsize=(10.2, 3.35 * len(picks)))
    for row, (why, (cy, cx)) in enumerate(picks):
        sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
        okz = mask[sl]
        chi = float(np.nanmean(pull[sl] ** 2)) if np.any(okz) else float("nan")
        vm = float(np.nanpercentile(stretch(np.where(okz, y[sl], np.nan), level, sig), 99.5))
        sel = inside & (np.abs(ax_xy[:, 0] - cx) < half) & (np.abs(ax_xy[:, 1] - cy) < half)
        for col, (img, title, kw) in enumerate(
            (
                (stretch(np.where(okz, y[sl], np.nan), level, sig), f"data\n{why}", dict(cmap="gray_r", vmin=-0.5, vmax=vm)),
                (stretch(mu[sl], level, sig), f"model, {int(sel.sum())} atoms here\n(dots: points; circles: extended, radius = size)", dict(cmap="gray_r", vmin=-0.5, vmax=vm)),
                (pull[sl], f"(data - model) / sigma\nmean square here {chi:.1f}", dict(cmap="RdBu_r", vmin=-6, vmax=6)),
            )
        ):
            ax = axes[row][col]
            im = ax.imshow(img, origin="lower", interpolation="nearest", extent=(cx - half, cx + half, cy - half, cy + half), **kw)
            ax.set_title(title, fontsize=8.5, color=INK)
            ax.tick_params(labelsize=7, colors=INK)
            if col == 1:
                for i in np.nonzero(sel)[0]:
                    if a_pt[i]:
                        ax.plot(ax_xy[i, 0] + 0.5, ax_xy[i, 1] + 0.5, ".", ms=3, color="#2a78d6")
                    else:
                        ax.add_patch(Circle((ax_xy[i, 0] + 0.5, ax_xy[i, 1] + 0.5), max(float(a_sig[i]), 0.4), fill=False, ec="#eb6834", lw=0.5))
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy - half, cy + half)
            if col == 2:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"{label}\nfour {2 * half}-pixel windows at full resolution, each chosen by the rule in its title", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    name = f"{root}_zooms.png"
    fig.savefig(out / name, dpi=105, bbox_inches="tight")
    plt.close(fig)
    figs.append({"file": name, "root": root, "kind": "zooms", "label": label, "windows": [[why, list(c)] for why, c in picks]})

    # ---- how the atoms are spread: by size, and how concentrated on the detector
    sizes = a_sig[inside]
    cell = 64
    gx = np.clip((ax_xy[inside, 0] // cell).astype(int), 0, w // cell)
    gy = np.clip((ax_xy[inside, 1] // cell).astype(int), 0, h // cell)
    counts = np.zeros((h // cell + 1, w // cell + 1))
    np.add.at(counts, (gy, gx), 1)
    srt = np.sort(counts.ravel())[::-1]
    top = max(1, int(round(0.05 * srt.size)))
    figs.append(
        {
            "root": root,
            "kind": "atoms",
            "n_inside": int(inside.sum()),
            "n_points": int((inside & a_pt).sum()),
            "n_extended": int((inside & ~a_pt).sum()),
            "size_pix_quartiles_extended": [float(q) for q in np.percentile(a_sig[inside & ~a_pt], [25, 50, 75])] if np.any(inside & ~a_pt) else [],
            "share_of_atoms_in_densest_5pct_of_64px_cells": float(srt[:top].sum() / max(srt.sum(), 1.0)),
            "flux_share_points": float(a_w[inside & a_pt].sum() / max(a_w[inside].sum(), 1e-30)),
        }
    )
    print("done", root, flush=True)

(out / "figures.json").write_text(json.dumps(figs, indent=1))
print("wrote", out / "figures.json")
