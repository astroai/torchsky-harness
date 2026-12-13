#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
manifest=${1:-$root/campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json}
run_id="psf-decam-$(date -u +%Y%m%d-%H%M%S)"
source_blob=$(gzip -n -c "$root/benchmarks/stage_psf_decam_mosaic.py" | base64 | tr -d '\n')
manifest_blob=$(gzip -n -c "$manifest" | base64 | tr -d '\n')
remote=$(cat <<'BASH'
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
unset PYTHONPATH
work="/scratch/src/$DECAM_STAGE_RUN"
export PIXI_CACHE_DIR="$work/pixi-cache" TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
cd "$work"
trap 'rc=$?; printf "exit-status %d\n" "$rc"' EXIT
printf '%s' "$DECAM_STAGE_SOURCE" | base64 -d | gzip -d > stage.py
printf '%s' "$DECAM_STAGE_MANIFEST" | base64 -d | gzip -d > manifest.json
sha256sum stage.py manifest.json
cat > pixi.toml <<'TOML'
[workspace]
name = "decam-mosaic-stage"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
python = "3.13.*"

[pypi-dependencies]
torchfits = "==1.3.3"
TOML
pixi install
pixi run --as-is python stage.py --manifest manifest.json --cache data --out coverage.json
sha256sum coverage.json
printf 'coverage-gzip-base64 '
gzip -n -c coverage.json | base64 -w 0
printf '\n'
BASH
)
remote_blob=$(printf '%s\n' "$remote" | gzip -n -c | base64 | tr -d '\n')
# CANFAR splits container arguments at whitespace. The bootstrap is one token.
bootstrap="__import__('sys').exit(__import__('subprocess').run(('bash',),input=__import__('gzip').decompress(__import__('base64').b64decode(__import__('os').environ['DECAM_STAGE_SCRIPT']))).returncode)"
canfar --log-level "${DECAM_CANFAR_LOG_LEVEL:-error}" create headless \
    images.canfar.net/astroai/base:26.11 --name "$run_id" \
    --cpu 1 --memory 1 --output json --env "DECAM_STAGE_RUN=$run_id" \
    --env "DECAM_STAGE_SOURCE=$source_blob" --env "DECAM_STAGE_MANIFEST=$manifest_blob" \
    --env "DECAM_STAGE_SCRIPT=$remote_blob" \
    -- /usr/local/bin/python3 -c "$bootstrap"
