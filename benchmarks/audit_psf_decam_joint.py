"""Audit fixed DECam fits with paired detector resampling and the original subset."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

DRAWS = 5000
SEED = 937442
NAMES = ("rms_mmag", "median_abs_mmag", "p90_abs_mmag")


def rms_median_tail(z):
    absolute = np.abs(z - np.median(z, axis=-1, keepdims=True))
    return np.stack(
        (
            np.mean(absolute**2, axis=-1) ** 0.5,
            np.median(absolute, axis=-1),
            np.quantile(absolute, 0.90, axis=-1),
        ),
        axis=-1,
    )


def paired(fits, chips, *, draws=DRAWS):
    """Use exactly the same held-out CCDs, with multiplicity, for every method."""
    names = list(fits)
    values = np.stack(list(fits.values()))
    if (
        values.ndim != 2
        or values.shape[1] != len(chips)
        or not np.isfinite(values).all()
    ):
        raise ValueError("incomplete flux differences")
    groups = [np.flatnonzero(chips == c) for c in np.unique(chips)]
    rng = np.random.default_rng(SEED)
    stats = rms_median_tail(values)
    resampled = np.stack(
        [
            rms_median_tail(values[:, np.concatenate([groups[k] for k in draw])])
            for draw in rng.integers(0, len(groups), size=(draws, len(groups)))
        ]
    )
    result = {}
    for left, right in (
        ("unit_huber", "piff"),
        ("unit_huber", "psfex"),
        ("trained_mesh", "torchsky_mesh"),
        ("trained_plane", "torchsky_mesh"),
        ("unit_huber/learned", "unit_huber"),
        ("unit_huber/student", "unit_huber"),
    ):
        i, j = names.index(left), names.index(right)
        interval = np.quantile(
            resampled[:, i] - resampled[:, j], [0.025, 0.975], axis=0
        )
        result[left + " minus " + right] = {
            key: dict(
                value=float(stats[i, k] - stats[j, k]),
                interval95=interval[:, k].tolist(),
            )
            for k, key in enumerate(NAMES)
        }
    return result


def ids(inputs):
    return list(
        zip(map(tuple, inputs["first"]), map(tuple, inputs["second"]), strict=True)
    )


def run(joint, precision, cpu):
    if (
        joint["inputs"] != precision["inputs"]
        or joint["subject"] != precision["subject"]
    ):
        raise ValueError(
            "joint and precision runs need identical pairs and installed subject"
        )
    rows = ids(joint["inputs"])
    primary = set(ids(cpu))
    if (
        len(rows) != 301
        or len(set(rows)) != 301
        or len(primary) != 296
        or not primary.issubset(rows)
    ):
        raise ValueError("changed primary or supplemented pairs")
    original = np.array([r in primary for r in rows])
    chips = np.array([first[0] for first, _ in rows])
    if any(u[0] != v[0] for u, v in rows) or len(np.unique(chips)) != 61:
        raise ValueError("unexpected CCD incidence")
    values = {}
    for name, methods in precision["scores"].items():
        for label, score in methods.items():
            f = np.array(score["flux"])
            if f.shape != (len(rows), 2) or not np.all(np.isfinite(f) & (f > 0)):
                raise ValueError("invalid fluxes")
            z = -2500 * np.log10(f[:, 1] / f[:, 0])
            np.testing.assert_allclose(
                rms_median_tail(z),
                [score[k.replace("_mmag", "_mag")] * 1000 for k in NAMES],
                atol=1e-10,
            )
            values[name if label == "shape" else name + "/" + label] = z
    for methods in joint["scores"].values():
        for score in methods.values():
            scales = np.array([row["scale"] for row in score["folds"]])[joint["fold"]]
            f = np.array(score["flux"])
            z = -2500 * np.log10(f[:, 1] / (scales * f[:, 0]))
            np.testing.assert_allclose(
                [np.mean(z * z) ** 0.5, np.median(abs(z)), np.quantile(abs(z), 0.9)],
                [score[k] for k in NAMES],
                atol=1e-10,
            )
    subset = {
        k: dict(zip(NAMES, rms_median_tail(v[original]).tolist(), strict=True))
        for k, v in values.items()
    }
    keys = [
        "unit_huber",
        "piff",
        "psfex",
        "torchsky_mesh",
        "trained_mesh",
        "trained_plane",
        "unit_huber/learned",
        "unit_huber/student",
    ]
    return dict(
        draws=DRAWS,
        seed=SEED,
        ccds=len(np.unique(chips)),
        original_ccds=len(np.unique(chips[original])),
        original_296=subset,
        paired_301=paired({k: values[k] for k in keys}, chips),
    )


def plot(precision, out):
    import matplotlib.pyplot as plt

    def centered(name):
        f = np.array(precision["scores"][name]["shape"]["flux"])
        z = -2500 * np.log10(f[:, 1] / f[:, 0])
        return z - np.median(z)

    x, y = centered("piff"), centered("unit_huber")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    stations = precision["diagnostics"]
    fig.suptitle(
        "DECaPS-East   /   301 stars on 61 detectors", weight="bold", fontsize=14
    )
    ax = axes[0]
    ax.axline((0, 0), slope=1, color="#8398a8", ls="--", lw=1, zorder=0)
    ax.scatter(x, y, s=13, color="#136580", alpha=0.62, linewidths=0)
    for star in stations["stars"]:
        i = star["index"]
        ax.scatter(x[i], y[i], color="#c74820", s=30, zorder=4)
        ax.annotate(
            "CCD " + str(star["first"][0]),
            (x[i], y[i]),
            xytext=(5, -7),
            textcoords="offset points",
            fontsize=9,
            color="#983610",
        )
    ax.set(
        xlim=(-440, 470),
        ylim=(-440, 470),
        xlabel="Piff  (mmag)",
        ylabel="Torchsky Unit Huber  (mmag)",
    )
    ax.set_aspect("equal")
    ax.set_title(
        "Same stars dominate both repeat errors", loc="left", fontsize=11, pad=12
    )
    ax = axes[1]
    models = [
        "unit_huber",
        "piff",
        "psfex",
        "torchsky_mesh",
        "trained_mesh",
        "trained_plane",
    ]
    labels = [
        "Unit Huber",
        "Piff",
        "PSFEx",
        "Torchsky mesh",
        "Joint mesh",
        "Joint plane",
    ]
    colors = ["#136580", "#66788b", "#66788b", "#136580", "#136580", "#136580"]
    for i, (m, color) in enumerate(zip(models, colors, strict=True)):
        z = abs(centered(m))
        ax.plot([np.median(z), np.quantile(z, 0.90)], [i, i], lw=2, color=color)
        ax.scatter(
            [np.median(z), np.quantile(z, 0.90)],
            [i, i],
            s=36,
            facecolors=[color, "white"],
            edgecolors=color,
        )
        for val, dx in [(np.median(z), -5), (np.quantile(z, 0.9), 5)]:
            ax.annotate(
                f"{val:.1f}",
                (val, i),
                xytext=(dx, 0),
                textcoords="offset points",
                va="center",
                ha="right" if dx < 0 else "left",
                fontsize=9,
                color=color,
            )
    ax.set(
        xlim=(0, 48),
        ylim=(5.7, -0.7),
        yticks=np.arange(6),
        yticklabels=labels,
        xlabel="Absolute repeat difference  (mmag)",
    )
    ax.set_title(
        "Median (filled) and 90th percentile (open)", loc="left", fontsize=11, pad=12
    )
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#d9e1e6", lw=0.6)
        ax.tick_params(length=0, pad=5)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument(
        "--original",
        type=Path,
        default=Path(
            "benchmarks/scorecards/20261211_decam_r_repeat/cpu/matched.json.gz"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [args.joint, args.precision, args.original]
    j, p, c = [
        json.loads(
            gzip.decompress(path.read_bytes())
            if path.suffix == ".gz"
            else path.read_bytes()
        )
        for path in sources
    ]
    result = run(j, p, c)
    result["sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (*sources, Path(__file__))
    }
    args.output.mkdir(parents=True, exist_ok=False)
    plot(p, args.output / "repeats.png")
    (args.output / "audit.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
