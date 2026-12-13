"""Plot paired full-plane flux differences and the separate transfer experiments."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.bench_psf_decam_residual_sky import repeat
from benchmarks.diagnose_psf_decam_repeats import delta
from torchsky_harness.subject import sha256


def compare(root):
    def read(folder):
        base = root / folder
        meta = json.loads((base / "scores.json").read_text())
        if meta["matched_sha256"] != sha256(base / "matched.json.gz"):
            raise ValueError("changed flux records")
        return json.loads(gzip.decompress((base / "matched.json.gz").read_bytes()))

    old = read("stars")["test"]
    chips = np.array(old["first"])[:, 0]
    if len(chips) != 301 or len(np.unique(chips)) != 61:
        raise ValueError("missing repeat stars")
    xp = read("xp")["full_plane"]["results"]
    dr4 = read("dr4")["full"]["results"]
    controls = {k: np.array(v)[:, :, 0] for k, v in old["flux"].items()}
    np.testing.assert_allclose(controls["torchsky_mesh"], dr4["mesh"]["shape"])
    arms = {
        "Piff": controls["piff"],
        "PSFEx": controls["psfex"],
        "Torchsky mesh": controls["torchsky_mesh"],
        "Grey refit": dr4["grey"]["shape"],
        "Direct colour": dr4["colour"]["shape"],
        "DR3 first": xp["spectral"]["shape"],
        "DR4 first": dr4["spectral"]["shape"],
        "DR4 shuffled": dr4["permuted"]["shape"],
    }
    stats = {}
    for key, a in arms.items():
        d = delta(np.array(a))
        stats[key] = dict(
            rms_mmag=float(np.sqrt(np.mean((d - np.median(d)) ** 2)) * 1000)
        )
        for name in ("Piff", "PSFEx", "Torchsky mesh", "Grey refit", "DR3 first"):
            stats[key][name] = repeat._difference(d, delta(np.array(arms[name])), chips)
    return stats


def plot(root):
    from matplotlib import pyplot as plt

    scores = compare(root)
    (root / "paired.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )

    def load(folder):
        return json.loads((root / folder / "scores.json").read_text())

    bulge = load("bulge")["results"]
    transfer = load("transfer")["scores"]
    fig = plt.figure(figsize=(12.6, 6.1), facecolor="white")
    layout = fig.add_gridspec(
        1,
        2,
        left=0.15,
        right=0.975,
        top=0.76,
        bottom=0.24,
        wspace=0.48,
        width_ratios=[1.04, 1],
    )
    ax, bx = layout.subplots()
    teal, orange, ink, slate = "#087766", "#af481b", "#122b43", "#65788a"
    fig.text(
        0.035,
        0.92,
        "How much does a second view help?",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.036,
        0.855,
        "DECaPS-East   /   Two r visits   /   Lower is better in both panels",
        fontsize=12,
        color=slate,
    )
    for p in (ax, bx):
        p.spines[:].set_visible(False)
        p.axvline(0, c=ink, lw=1.1)
        p.grid(axis="x", color="#dfE6ec", lw=0.7)
        p.set_axisbelow(True)
        p.tick_params(length=0, labelsize=10, pad=6, colors=ink)
    for i, (k, q) in enumerate(scores.items()):
        s = q["Torchsky mesh"]
        ax.errorbar(
            s["rms_difference_mag"] * 1e3,
            -i,
            xerr=s["jackknife_se_mag"] * 1e3,
            fmt="o",
            ms=6,
            lw=1.6,
            capsize=3,
            color=teal if k == "DR4 first" else slate,
        )
    ax.set_yticks(-np.arange(len(scores)), list(scores))
    ax.set_ylim(-7.7, 0.7)
    ax.set_title(
        "Stellar repeat scatter",
        fontsize=14,
        loc="left",
        weight="bold",
        color=ink,
        pad=14,
    )
    ax.set_xlabel("Difference from Torchsky mesh (mmag)", labelpad=10, color=ink)
    labels = ["Add g, all CCDs", "Add HST", "Add CFHT", "Add all three"]
    for j, (v, detail) in enumerate(bulge.items()):
        points = []
        for data, arm in [(transfer[v], "blend")] + [
            (detail["scores"], "guarded_" + k) for k in ("hst", "cfht", "joint")
        ]:
            points.append(
                100 * (data[arm]["pixel_rms"] / data["repeat"]["pixel_rms"] - 1)
            )
        y = -np.arange(4) + 0.13 * (1 - 2 * j)
        bx.barh(
            y,
            points,
            height=0.21,
            label=("2021 target", "2023 target")[j],
            color=(teal, orange)[j],
        )
    bx.axhline(-0.5, c="#bcc9d1", ls="--", lw=1)
    bx.set_yticks(-np.arange(4), labels)
    bx.set_title(
        "Held-out pixel RMS", fontsize=14, loc="left", weight="bold", color=ink, pad=14
    )
    bx.set_xlabel("Change from the other r visit alone (%)", labelpad=10, color=ink)
    bx.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.34),
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.035,
        0.055,
        "Left    301 stars on 61 CCDs. Bars show one paired CCD jackknife standard error.\nRight  The last three rows use one Hubble footprint and downweight disagreeing references.",
        fontsize=9,
        color=slate,
        linespacing=1.6,
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    plot(parser.parse_args().root)
