"""Stream verified public MegaCam exposures through the paired ablation on scratch."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


CONTRASTS = (
    "wings_pooled=pooled_core:pooled_wings",
    "wings_with_detector=detector_core:detector_wings",
    "detector_with_core=pooled_core:detector_core",
    "detector_with_wings=pooled_wings:detector_wings",
    "blank_sky=detector_wings:detector_wings_sky",
    "blank_sky_with_centres=detector_wings_centres:detector_wings_sky_centres",
    "refine_centres=detector_wings:detector_wings_centres",
    "refine_centres_with_sky=detector_wings_sky:detector_wings_sky_centres",
    "robust_pixels=detector_wings_sky_centres:detector_wings_sky_centres_robust",
    "full_against_empirical=empirical_extended:detector_wings_sky_centres_robust",
    "full_against_piff=piff:detector_wings_sky_centres_robust",
    "full_against_photutils=photutils_epsf:detector_wings_sky_centres_robust",
    "full_against_mccd=mccd:detector_wings_sky_centres_robust",
)
GAIA_ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_COLUMNS = "source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,bp_rp,ruwe"


def _verify_exposure(row, path):
    if path.stat().st_size != row["size_bytes"]:
        raise ValueError(f"{path.name} has the wrong archive size")
    for name in ("md5", "sha256"):
        if expected := row.get(name):
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, name).hexdigest()
            if actual != expected.lower():
                raise ValueError(f"{path.name} failed its archive {name} check")


def _gaia_query(cone):
    ra = float(cone["center_ra_deg"])
    dec = float(cone["center_dec_deg"])
    radius = float(cone["radius_deg"])
    if cone["release"] != "DR3" or not (
        0 <= ra < 360 and -90 <= dec <= 90 and 0 < radius <= 5
    ):
        raise ValueError("invalid Gaia DR3 cone in the exposure manifest")
    return f"""SELECT {GAIA_COLUMNS}
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.8f},{dec:.8f},{radius:.8f}))
AND phot_g_mean_mag BETWEEN 15 AND 20.8 AND ruwe<1.4 AND bp_rp IS NOT NULL
ORDER BY source_id
"""


def _image_input(row, directory):
    exposure = str(row["exposure"])
    if not re.fullmatch(r"[0-9]{7}", exposure) or not row.get("md5"):
        raise ValueError("expected a seven-digit MegaCam exposure and archive MD5")
    image = directory / f"{exposure}p.fits.fz"
    uri = row["uri"]
    if uri in (f"vault:/cfis/pitcairn/{image.name}", f"vos:cfis/pitcairn/{image.name}"):
        uri = f"vos:cfis/pitcairn/{image.name}"
    else:
        raise ValueError(f"unsupported calibrated archive address {uri!r}")
    if not image.exists():
        staged = image.with_suffix(".partial")
        subprocess.run(["vcp", uri, str(staged)], check=True)
        _verify_exposure(row, staged)
        staged.rename(image)
    else:
        _verify_exposure(row, image)
    return image


def _gaia_input(cone, directory):
    query = directory / "gaia.adql"
    query.write_text(_gaia_query(cone))
    gaia = directory / "gaia.csv"
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "180",
            "--get",
            GAIA_ENDPOINT,
            "--data",
            "REQUEST=doQuery",
            "--data",
            "LANG=ADQL",
            "--data",
            "FORMAT=csv",
            "--data-urlencode",
            f"QUERY@{query}",
            "-o",
            str(gaia),
        ],
        check=True,
    )
    with gaia.open() as stream:
        if stream.readline().strip().lower() != GAIA_COLUMNS or not stream.readline():
            raise ValueError("empty or invalid common Gaia catalog")
    return gaia


def _compact(source, destination):
    report = json.loads(source.read_text())
    for key in ("training_ids", "reserved_stars", "metrics"):
        report.pop(key, None)
    for method in report["paired_measurable_support"]["metrics"].values():
        method.pop("star_residuals", None)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _publish(path, marker):
    raw = path.read_bytes()
    print(f"{marker}_SCORE_SHA256 {hashlib.sha256(raw).hexdigest()}", flush=True)
    encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    for offset in range(0, len(encoded), 1000):
        print(f"{marker}_SCORE_BASE64 {encoded[offset : offset + 1000]}")
    print(f"{marker}_EXIT 0", flush=True)


def run(manifest, work, *, device, steps):
    if not work.resolve().is_relative_to("/scratch"):
        raise ValueError("MegaCam batch working directory must be under /scratch")
    config = json.loads(manifest.read_text())
    rows = config["exposures"]
    exposures = [str(row["exposure"]) for row in rows]
    if len(rows) < 2 or len(exposures) != len(set(exposures)):
        raise ValueError("expected a multi-exposure cohort with unique exposure IDs")
    work.mkdir(parents=True, exist_ok=False)
    gaia = _gaia_input(config["gaia"], work)
    status = {}
    reports = []
    blocks = []
    for row in rows:
        exposure = str(row["exposure"])
        if not re.fullmatch(r"[0-9]{7}", exposure):
            raise ValueError("invalid MegaCam exposure identifier")
        directory = work / exposure
        directory.mkdir()
        result = directory / "score.json"
        print(f"MEGACAM_EXPOSURE {exposure} starting", flush=True)
        try:
            image = _image_input(row, directory)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.bench_psf_megacam_focal_plane",
                    "--ablation",
                    "--device",
                    device,
                    "--extended-steps",
                    str(steps),
                    "--image",
                    str(image),
                    "--gaia",
                    str(gaia),
                    "--out",
                    str(result),
                ],
                check=True,
            )
            compact = directory / "compact.json"
            _compact(result, compact)
            _publish(compact, f"MEGACAM_{exposure}")
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            status[exposure] = {"status": "failed", "reason": str(exc)}
            print(f"MEGACAM_EXPOSURE {exposure} failed {exc}", flush=True)
        else:
            status[exposure] = {
                "status": "scored",
                "file": f"{exposure}/score.json",
                "compact": f"{exposure}/compact.json",
            }
            reports.extend(("--report", f"{exposure}={compact}"))
            blocks.extend(("--block", f"{exposure}={row['block']}"))
    aggregate = work / "paired.json"
    aggregate_exit = None
    if reports:
        contrasts = [
            item for contrast in CONTRASTS for item in ("--contrast", contrast)
        ]
        aggregate_exit = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.score_psf_megacam_ablation",
                *reports,
                *blocks,
                *contrasts,
                "--out",
                str(aggregate),
            ],
            check=False,
        ).returncode
    result = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "gaia_sha256": hashlib.sha256(gaia.read_bytes()).hexdigest(),
        "device": device,
        "steps": steps,
        "exposures": status,
        "aggregate_exit_code": aggregate_exit,
        "paired_results": json.loads(aggregate.read_text())
        if aggregate.is_file()
        else None,
    }
    summary = work / "summary.json"
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    _publish(summary, "MEGACAM_BATCH")
    if (
        aggregate_exit != 0
        or not aggregate.is_file()
        or any(row["status"] != "scored" for row in status.values())
    ):
        raise SystemExit(
            "MegaCam ablation batch is incomplete; see the emitted reports"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=720)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args.manifest, args.work, device=args.device, steps=args.steps)


if __name__ == "__main__":
    main()
