"""Audit matched native flux pairs and plot DECam repeatability on DETSEC."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.bench_psf_decam_repeats import ALL, VISITS, pilot, score_pairs, sha256


STYLE = {
    "torchsky_mesh": ("TorchSky · mesh", "#057767"),
    "psfex": ("PSFEx", "#bd5420"),
    "piff": ("Piff", "#3155a5"),
    "torchsky_plane": ("TorchSky · plane", "#132f48"),
    "torchsky_plane_blocks": ("TorchSky · plane + blocks", "#132f48"),
    "stamp_sum": ("Stamp sum", "#132f48"),
}


def audit(directory, *, supplement=False):
    results = directory / "cpu"
    primary = results / "scores.json"
    report = json.loads(primary.read_text())
    if report["protocol_sha256"] != sha256(directory / "protocol.json") or report[
        "detector_sha256"
    ] != sha256(results / "detectors.json.gz"):
        raise ValueError("repeat measurements or protocol changed")
    if supplement:
        results = results / "supplement"
        report = json.loads((results / "scores.json").read_text())
        if report["primary_sha256"] != sha256(primary):
            raise ValueError("supplement belongs to another comparison")
    path = results / "matched.json.gz"
    if report["matched"]["matched_sha256"] != sha256(path):
        raise ValueError("matched photometry changed")
    archive = json.loads(gzip.decompress(path.read_bytes()))
    if supplement:
        baseline = json.loads(
            gzip.decompress((primary.parent / "matched.json.gz").read_bytes())
        )

        def ids(table):
            return [
                tuple(a + b)
                for a, b in zip(table["first"], table["second"], strict=True)
            ]

        index = {identity: i for i, identity in enumerate(ids(archive))}
        original = [index[identity] for identity in ids(baseline)]
        for fit, arms in baseline["flux"].items():
            for name, values in arms.items():
                np.testing.assert_allclose(
                    np.asarray(archive["flux"][fit][name])[original],
                    values,
                    rtol=1e-10,
                    atol=1e-10,
                )
    if tuple(archive["visits"]) != VISITS:
        raise ValueError("wrong visit pair")
    pairs = {k: np.asarray(archive[k]) for k in ("first", "second")}
    n = report["matched"]["pairs"]
    for label, visit in zip(pairs, VISITS, strict=True):
        values = pairs[label]
        observed = {str(c): int((values[:, 0] == c).sum()) for c in pilot.CHIPS}
        if (
            values.shape != (n, 2)
            or len(np.unique(values, axis=0)) != n
            or observed != report["matched"]["pairs_by_ccd"][str(visit)]
        ):
            raise ValueError("inconsistent or nonunique matched source IDs")
    separation = np.asarray(archive["separation_arcsec"])
    if separation.shape != (n,) or not ((0 <= separation) & (separation <= 0.5)).all():
        raise ValueError("invalid matching distance")
    residuals = {}
    for fit in ("gaussian", "huber"):
        flux = {k: np.asarray(v) for k, v in archive["flux"][fit].items()}
        recalculated = score_pairs(pairs, flux)
        for method in ALL:
            original = report["scores"][fit]["methods"][method]
            for key in (
                "median_offset_mag",
                "median_abs_mag",
                "p90_abs_mag",
                "rms_mag",
            ):
                np.testing.assert_allclose(
                    recalculated["methods"][method][key],
                    original[key],
                    rtol=1e-12,
                    atol=1e-14,
                )
            if fit == "gaussian":
                # Recompute from separate log fluxes as a cross-check on the ratio.
                m = -2500.0 * np.log10(flux[method])
                diff = m[:, 1] - m[:, 0]
                residuals[method] = diff - np.median(diff)
                np.testing.assert_allclose(
                    np.linalg.norm(residuals[method]) / np.sqrt(n),
                    1000 * original["rms_mag"],
                    atol=1e-9,
                )
    layout = json.loads((directory / "layout.json").read_text())
    if sorted(row["ccd"] for row in layout) != list(pilot.CHIPS):
        raise ValueError("missing active CCD in the focal plane")
    return report, layout, pairs["first"][:, 0], residuals


def _geometry(layout):
    boxes = {}
    for row in layout:
        bounds = re.fullmatch(r"\[(\d+):(\d+),(\d+):(\d+)\]", row["detsec"])
        if bounds is None:
            raise ValueError("missing native DETSEC")
        x0, x1, y0, y1 = map(int, bounds.groups())
        boxes[row["ccd"]] = (
            min(x0, x1),
            min(y0, y1),
            abs(x1 - x0) + 1,
            abs(y1 - y0) + 1,
        )
    return boxes


def draw(report, layout, chips, residuals, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ink, muted = "#102b40", "#54697a"
    shape = "shift_shape" in report["scores"]
    primary, comparison = ("shift_shape", "fixed") if shape else ("gaussian", "huber")
    title = (
        "DECam  /  Additional coverage check in the r band"
        if "extra" in report
        else "DECam  /  Repeat photometry in the r band"
    )
    boxes = _geometry(layout)
    displayed = tuple(STYLE)[:3]
    values = {
        name: {
            c: float(np.sqrt(np.mean(np.square(residuals[name][chips == c]))))
            for c in np.unique(chips)
        }
        for name in displayed
    }
    active = [s for table in values.values() for s in table.values() if s > 0]
    norm = LogNorm(vmin=min(active), vmax=max(active))
    cmap = plt.get_cmap("viridis_r")
    fig = plt.figure(figsize=(14, 9.25), facecolor="#ffffff")
    fig.text(
        0.047,
        0.944,
        title + ("  /  Local shape fit" if shape else ""),
        fontsize=21,
        weight="bold",
        color=ink,
    )
    line = (
        f"22 Mar 2021 to 4 Mar 2023    •    {len(chips):,} matched stars    •    "
        f"{len(np.unique(chips))} CCDs with pairs    •    "
        f"{report['coverage']['jointly_scored']} of 122 detector-visits scored"
    )
    fig.text(0.048, 0.906, line, color=muted, fontsize=11)
    for i, name in enumerate(displayed):
        ax = fig.add_axes((0.04 + 0.308 * i, 0.505, 0.294, 0.321))
        for c, (x, y, w, h) in boxes.items():
            value = values[name].get(c)
            color = cmap(norm(value)) if value else (0.88, 0.9, 0.92, 1)
            text_color = (
                ink if np.dot(color[:3], [0.21, 0.72, 0.07]) > 0.56 else "white"
            )
            ax.add_patch(
                Rectangle(
                    (x, y), w, h, facecolor=color, edgecolor="white", linewidth=1.2
                )
            )
            ax.text(
                x + w / 2,
                y + h / 2,
                str(c),
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.8,
            )
        ax.autoscale_view()
        ax.margins(0.01)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(
            STYLE[name][0], fontsize=13, fontweight="bold", color=STYLE[name][1], pad=9
        )
    scale_ax = fig.add_axes((0.936, 0.542, 0.012, 0.245))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=scale_ax)
    ticks = np.geomspace(min(active), max(active), 5)
    bar.set_ticks(ticks)
    bar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{x:.2g}" if x < 10 else f"{x:.0f}")
    )
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    bar.ax.tick_params(labelsize=8, colors=muted)
    bar.ax.set_title("mmag", fontsize=9, color=muted, pad=8)
    bar.outline.set_visible(False)
    fig.text(
        0.048,
        0.466,
        "Repeat RMS by 2021 CCD on a shared log scale. Gray tiles have no matched stars. CCD 61 was offline."
        if "extra" not in report
        else "Repeat RMS by 2021 CCD on a shared log scale. Adds targets selected by matching positions on CCDs without repeats. CCD 61 was offline.",
        fontsize=9.8,
        color=muted,
    )
    ax = fig.add_axes((0.081, 0.14, 0.365, 0.23))
    for name in displayed:
        delta = np.sort(abs(residuals[name]))
        ax.step(
            delta,
            100 * np.arange(1, len(delta) + 1) / len(delta),
            where="post",
            color=STYLE[name][1],
            label=STYLE[name][0],
            lw=2.1,
        )
    # Include exact zeros and keep most of the axis for measurable scatter.
    maximum = max(float(np.max(np.abs(residuals[k]))) for k in displayed)
    ax.set_xscale("symlog", linthresh=2)
    ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    ax.set_xticks([t for t in ticks if t <= maximum * 1.05])
    ax.set_xlim(0, maximum * 1.05)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#d8e3e9", lw=0.8)
    ax.tick_params(colors=muted, labelsize=9)
    ax.set_xlabel("Absolute repeat difference (mmag)", color=ink, fontsize=10)
    ax.set_ylabel("Stars within threshold (%)", color=ink, fontsize=10)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bdcbd2")
    ax.set_title(
        "Repeat scatter across matched stars",
        loc="left",
        color=ink,
        weight="bold",
        fontsize=12,
        pad=13,
    )
    fig.text(
        0.498,
        0.394,
        "Absolute differences and RMS  /  mmag",
        color=ink,
        weight="bold",
        fontsize=12,
    )
    table = fig.add_axes((0.498, 0.114, 0.461, 0.25))
    table.axis("off")
    for col, x in zip(
        (
            "Calibration",
            "Median",
            "90th pct.",
            "RMS",
            "Fixed RMS" if shape else "Huber RMS",
        ),
        (0, 0.522, 0.665, 0.795, 1.0),
        strict=True,
    ):
        table.text(
            x,
            0.97,
            col,
            fontsize=9.4,
            weight="bold",
            color=muted,
            ha="right" if x else "left",
        )
    for i, (key, (name, color)) in enumerate(STYLE.items()):
        row = report["scores"][primary]["methods"][key]
        other = report["scores"][comparison]["methods"][key]
        y = 0.808 - 0.147 * i
        table.axhline(y + 0.103, color="#dce3e8", lw=0.7)
        table.text(
            0,
            y,
            name,
            fontsize=10.2,
            color=color,
            weight="bold" if key in displayed else "normal",
        )
        for x, k in zip(
            (0.522, 0.665, 0.795, 1),
            ("median_abs_mag", "p90_abs_mag", "rms_mag", "other"),
            strict=True,
        ):
            value = other["rms_mag"] if k == "other" else row[k]
            label = (
                "—" if key == "stamp_sum" and k == "other" else f"{1000 * value:.2f}"
            )
            table.text(x, y, label, fontsize=10.2, color=ink, ha="right")
    fig.text(
        0.048,
        0.036,
        "Exploratory replay. Same stars and sky prior. Local shifts and shape changes fit jointly with flux. Fixed RMS uses the original profiles. No star clipping."
        if shape
        else "One median magnitude offset removed per method. No star clipping. Gaussian flux fits throughout except the Huber column. Two visits measure repeatability.",
        color=muted,
        fontsize=9.5,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    opts = parser.parse_args()
    draw(*audit(opts.scorecard), opts.scorecard / "repeatability.png")
    if (opts.scorecard / "cpu/supplement/scores.json").exists():
        draw(
            *audit(opts.scorecard, supplement=True),
            opts.scorecard / "coverage-check.png",
        )
