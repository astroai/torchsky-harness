"""Submit a frozen MegaCam PSF comparison with a scratch-only workspace."""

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
import shlex
import tarfile
from urllib.parse import urlencode

if __package__:
    from . import _psf_checkpoint
else:
    import _psf_checkpoint

BENCHMARK = "benchmarks/bench_psf_mccd.py"
RUNNER = "scripts/canfar/run_psf_mccd.sh"
PUBLIC_FILES = (
    "benchmarks/bench_psf_megacam_focal_plane.py",
    "benchmarks/bench_psf_weak_lensing.py",
    "benchmarks/bench_piff_reserved_stars.py",
    "benchmarks/score_psf_science.py",
    "src/torchsky_harness/__init__.py",
    "src/torchsky_harness/subject.py",
    "scripts/install_subject.py",
    "benchmarks/scorecards/20261205_megacam_full_focal_plane_canfar/gaia_query.adql",
)
ABLATION_MANIFEST = (
    "campaigns/continuous_sky/protocol/in/psf_megacam_ablation_20261211.json"
)
ABLATION_FILES = (
    ABLATION_MANIFEST,
    "benchmarks/_psf_megacam_ablation_fit.py",
    "benchmarks/score_psf_megacam_ablation.py",
    "scripts/canfar/run_psf_megacam_ablation.py",
)
BOOTSTRAP = (
    "__import__('sys').exit(__import__('subprocess').run(('bash',),input="
    "__import__('gzip').decompress(__import__('base64').urlsafe_b64decode("
    "__import__('os').environ['MCCD_BOOT']+'==='))).returncode)"
)


def _encode(content):
    # Use URL-safe text without padding because the service splits VAR=VALUE.
    return base64.urlsafe_b64encode(content).decode().rstrip("=")


def payload(root, subject, public, mosaic_ablation=False):
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz") as bundle:
        for name in (BENCHMARK, RUNNER):
            bundle.add(root / name, arcname=name)
        if public:
            files = (
                (*PUBLIC_FILES, *ABLATION_FILES) if mosaic_ablation else PUBLIC_FILES
            )
            for name in files:
                bundle.add(root / name, arcname=name)
            for name in ("empirical_psf.py", "epsf.py"):
                bundle.add(
                    subject / "src/torchsky/map/operators" / name,
                    arcname=f"subject-overlay/{name}",
                )
    return _encode(source.getvalue())


def launcher(
    archive,
    mosaic_accuracy=False,
    cuda=False,
    *,
    mosaic_ablation=False,
    digest=None,
    summary_directory=None,
    vault=None,
):
    retain = ""
    if summary_directory is not None:
        if not mosaic_ablation or archive != "public":
            raise ValueError("only public mosaic ablations can retain diagnostics")
        retain = f"""results={shlex.quote(summary_directory)}
if mkdir -p "$(dirname "$results")" && mkdir "$results"; then
  exec > >(tee "$results/session.log") 2>&1
  trap 'rc=$?; printf "%s\\n" "$rc" > "$results/exit-status" || true' EXIT
fi"""
    verify = "sha256sum payload.tar.gz"
    if digest is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("expected SHA256 digest")
        verify = f"printf '%s  %s\\n' '{digest}' payload.tar.gz | sha256sum -c -"
    if mosaic_ablation:
        options = "--mosaic-ablation"
    else:
        options = "--mosaic-accuracy" if mosaic_accuracy else "--full-iterations"
    if cuda:
        options += " --cuda"
    body = f"""set -euo pipefail
stage=/scratch/mccd-bootstrap
{retain}
mkdir -p "$stage"
cd "$stage"
/usr/local/bin/python3 -c 'import base64,os; open("payload.tar.gz","wb").write(base64.urlsafe_b64decode(os.environ["MCCD_PAYLOAD"]+"==="))'
{verify}
tar -xzf payload.tar.gz
bash "$stage/{RUNNER}" {shlex.quote(archive)} "$stage/{BENCHMARK}" /scratch/src/psf-mccd {options}
"""
    if vault is not None:
        if summary_directory is None:
            raise ValueError("Vault output requires public summary retention")
        body = _psf_checkpoint.wrap(body, vault)
    return _encode(gzip.compress(body.encode(), mtime=0))


def main():
    from canfar.sessions import Session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="psf-mccd-megacam-full")
    parser.add_argument(
        "--archive",
        default="public",
        help="existing read-only run inputs or 'public' to fetch directly on scratch",
    )
    parser.add_argument(
        "--subject",
        type=Path,
        help="torchsky checkout supplying the public replay's ePSF overlay",
    )
    parser.add_argument("--image", default="images.canfar.net/astroai/improc:latest")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--ram", type=int, default=8)
    parser.add_argument(
        "--vault-prefix", help="also retain compact scores in vault:account"
    )
    parser.add_argument(
        "--receipt", type=Path, help="record the session and submitted archive digest"
    )
    parser.add_argument(
        "--retain-summary",
        action="store_true",
        help="keep the public ablation log, compact scores and exit status on ARC",
    )
    parser.add_argument(
        "--gpu", action="store_true", help="request one GPU for the mosaic accuracy fit"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--mosaic-accuracy",
        action="store_true",
        help="run the hierarchical ePSF and matched Piff and Photutils comparisons",
    )
    modes.add_argument(
        "--mosaic-ablation",
        action="store_true",
        help="evaluate matched PSF changes over the frozen multi-exposure cohort",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    offline_archive = args.archive != "public"
    if (args.mosaic_accuracy or args.mosaic_ablation) and offline_archive:
        parser.error(
            "--mosaic-accuracy requires the released subject and current bundled sources"
        )
    if args.gpu and not (args.mosaic_accuracy or args.mosaic_ablation):
        parser.error("--gpu requires a mosaic accuracy or ablation run")
    if min(args.cores, args.ram) < 1:
        parser.error("--cores and --ram must be positive")
    if args.receipt is not None and args.receipt.exists():
        parser.error("--receipt must be a new file")
    if args.retain_summary and (not args.mosaic_ablation or not args.receipt):
        parser.error("--retain-summary requires --mosaic-ablation and --receipt")
    if args.vault_prefix is not None and not args.retain_summary:
        parser.error("--vault-prefix requires --retain-summary")
    source = args.subject or root.parent / "torchsky"
    packed = payload(root, source, not offline_archive, args.mosaic_ablation)
    blob = base64.urlsafe_b64decode(packed + "===")
    digest = hashlib.sha256(blob).hexdigest()
    summary_directory = None
    vault = None
    if args.retain_summary:
        run_id = datetime.now(timezone.utc).strftime("psf-megacam-%Y%m%d-%H%M%S-")
        summary_directory = f"/arc/projects/ots/torchsky-runs/{run_id}{digest[:10]}"
        if args.vault_prefix is not None:
            vault = _psf_checkpoint.destination(
                args.vault_prefix, Path(summary_directory).name
            )
    params = [
        ("name", args.name),
        ("image", args.image),
        ("cores", args.cores),
        ("ram", args.ram),
        ("type", "headless"),
        ("cmd", "/usr/local/bin/python3"),
        ("args", f"-c {BOOTSTRAP}"),
        (
            "env",
            "MCCD_BOOT="
            + launcher(
                args.archive,
                args.mosaic_accuracy,
                args.gpu,
                mosaic_ablation=args.mosaic_ablation,
                digest=digest,
                summary_directory=summary_directory,
                vault=vault,
            ),
        ),
        ("env", "MCCD_PAYLOAD=" + packed),
    ]
    if args.gpu:
        params.append(("gpus", 1))
    # Long source bundles exceed the query-string transport's request limit.
    with Session() as client:
        response = client.client.post(
            "session",
            content=urlencode(params).encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    reply = response.text.strip()
    if response.status_code != 200 or not re.fullmatch(r"[a-z0-9]{8}", reply):
        raise SystemExit(f"CANFAR {response.status_code}: {reply[:250]}")
    print(reply)
    if args.receipt is not None:
        record = {
            "session": reply,
            "submitted_utc": datetime.now(timezone.utc).isoformat(),
            "name": args.name,
            "image": args.image,
            "requested_cores": args.cores,
            "requested_ram_gb": args.ram,
            "requested_gpus": int(args.gpu),
            "working_directory": "/scratch/src/psf-mccd",
            "payload_sha256": digest,
            "payload_bytes": len(blob),
        }
        if summary_directory is not None:
            record["summary_directory"] = summary_directory
        if vault is not None:
            record["vault_scores"] = f"{vault}.scores.log"
        with args.receipt.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
