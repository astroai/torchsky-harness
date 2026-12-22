"""Submit the frozen DECam full-mosaic PSF pilot on CANFAR scratch."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import urlencode

if __package__:
    from . import _psf_checkpoint
else:
    import _psf_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RUNNER = "scripts/canfar/run_psf_decam.sh"
MANIFEST = "campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json"
WORK = "/scratch/src/psf-decam"
HARNESS_FILES = (
    RUNNER,
    MANIFEST,
    "benchmarks/__init__.py",
    "benchmarks/bench_psf_decam_multiband.py",
    "benchmarks/stage_psf_decam_mosaic.py",
    "benchmarks/_psfex.py",
    "benchmarks/bench_psf_matched_shapes.py",
    "benchmarks/bench_piff_reserved_stars.py",
    "benchmarks/bench_psf_weak_lensing.py",
    "benchmarks/score_psf_science.py",
    "benchmarks/_psf_decam_model.py",
    "src/torchsky_harness/__init__.py",
    "src/torchsky_harness/subject.py",
    "scripts/install_subject.py",
)
OVERLAY = ("empirical_psf.py", "epsf.py", "background.py")
BOOTSTRAP = (
    "__import__('sys').exit(__import__('subprocess').run(('bash',),input="
    "__import__('gzip').decompress(__import__('base64').urlsafe_b64decode("
    "__import__('os').environ['DECAM_BOOT']+'==='))).returncode)"
)


def _encode(content: bytes) -> str:
    # The service splits VAR=VALUE, so keep padding out of environment values.
    return base64.urlsafe_b64encode(content).decode().rstrip("=")


def payload(root: Path, subject: Path) -> bytes:
    """Pack the exact harness and overlay bytes with stable tar metadata."""
    files = {name: root / name for name in HARNESS_FILES}
    files.update(
        {
            f"subject-overlay/{name}": subject / "src/torchsky/map/operators" / name
            for name in OVERLAY
        }
    )
    source = io.BytesIO()
    with gzip.GzipFile(fileobj=source, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for name, path in files.items():
                data = path.read_bytes()
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                bundle.addfile(entry, io.BytesIO(data))
    return source.getvalue()


def launcher(cpu: bool, digest: str, run_id: str, *, vault=None) -> str:
    device = "cpu" if cpu else "cuda"
    body = f"""set -euo pipefail
trap 'rc=$?; printf "DECAM_EXIT %d\\n" "$rc"' EXIT
export PYTHONNOUSERSITE=1
unset PYTHONPATH
work={WORK}
mkdir -p /scratch/src
mkdir "$work"
mkdir "$work/bundle"
# Persist only compact diagnostics. A disconnected ARC mount must not
# prevent the scratch-only data path from running.
results=/arc/projects/ots/torchsky-runs/{run_id}
if mkdir -p "$(dirname "$results")" && mkdir "$results"; then
  export DECAM_CHECKPOINT="$results"
  exec > >(tee "$results/session.log") 2>&1
fi
cd "$work/bundle"
/usr/local/bin/python3 -c 'import base64,os; open("payload.tar.gz","wb").write(base64.urlsafe_b64decode(os.environ["DECAM_PAYLOAD"]+"==="))'
printf '%s  %s\\n' '{digest}' payload.tar.gz | sha256sum -c -
printf 'DECAM_PAYLOAD_SHA256 %s\\n' '{digest}'
tar -xzf payload.tar.gz
unset DECAM_PAYLOAD DECAM_BOOT
trap - EXIT
exec bash "$work/bundle/{RUNNER}" "$work" {device}
"""
    if vault is not None:
        body = _psf_checkpoint.wrap(body, vault)
    return _encode(gzip.compress(body.encode(), mtime=0))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="psf-decam-full-mosaic")
    parser.add_argument("--subject", type=Path, default=ROOT.parent / "torchsky")
    parser.add_argument("--image", default="images.canfar.net/astroai/improc:latest")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--ram", type=int, default=12)
    parser.add_argument(
        "--vault-prefix", help="also retain compact scores in vault:account"
    )
    parser.add_argument("--receipt", type=Path, required=True, help="new receipt file")
    parser.add_argument(
        "--cpu", action="store_true", help="run the pilot without a GPU"
    )
    args = parser.parse_args(argv)
    if min(args.cores, args.ram) < 1:
        parser.error("--cores and --ram must be positive")
    if args.receipt.exists():
        parser.error("--receipt must be a new file")

    archive = payload(ROOT, args.subject)
    digest = hashlib.sha256(archive).hexdigest()
    run_id = (
        datetime.now(timezone.utc).strftime("psf-decam-%Y%m%d-%H%M%S-") + digest[:10]
    )
    vault = None
    if args.vault_prefix is not None:
        vault = _psf_checkpoint.destination(args.vault_prefix, run_id)
    params = [
        ("name", args.name),
        ("image", args.image),
        ("cores", args.cores),
        ("ram", args.ram),
        ("type", "headless"),
        ("cmd", "/usr/local/bin/python3"),
        ("args", f"-c {BOOTSTRAP}"),
        ("env", "DECAM_BOOT=" + launcher(args.cpu, digest, run_id, vault=vault)),
        ("env", "DECAM_PAYLOAD=" + _encode(archive)),
    ]
    if not args.cpu:
        params.append(("gpus", 1))
    record = {
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "image": args.image,
        "requested_cores": args.cores,
        "requested_ram_gb": args.ram,
        "requested_gpus": int(not args.cpu),
        "working_directory": WORK,
        "summary_directory": f"/arc/projects/ots/torchsky-runs/{run_id}",
        "payload_sha256": digest,
        "payload_bytes": len(archive),
    }
    if vault is not None:
        record["vault_scores"] = f"{vault}.scores.log"
    from canfar.sessions import Session

    # Reserve the receipt before submission so concurrent runs cannot share it.
    with args.receipt.open("x") as stream:
        # The source bundle is too long for CANFAR's query-string transport.
        with Session() as client:
            response = client.client.post(
                "session",
                content=urlencode(params).encode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        reply = response.text.strip()
        if response.status_code != 200 or not re.fullmatch(r"[a-z0-9]{8}", reply):
            raise SystemExit(f"CANFAR {response.status_code}: {reply[:250]}")
        json.dump({"session": reply, **record}, stream, indent=2)
        stream.write("\n")
    print(reply)


if __name__ == "__main__":
    main()
