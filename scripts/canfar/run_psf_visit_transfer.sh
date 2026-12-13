#!/usr/bin/env bash
# Run independent visit calibration and held crowded-field PSF scoring.
set -euo pipefail
run_id=${1:?usage: run_psf_visit_transfer.sh RUN_ID [--select-guides|--select-companions]}
shift
[[ "$run_id" =~ ^psf-(sextans|visit)-[0-9]{8}-[0-9]{6}$ ]]
native=sextans-native
geometry=sextans-geometry.json
if [[ "$run_id" == psf-visit-* ]]; then
    native=visit-native
    geometry=visit-geometry.json
fi
[[ $# -eq 0 || ( $# -eq 1 && "$1" =~ ^--select-(guides|companions)$ ) ]]
stage="/arc/projects/ots/torchsky-runs/$run_id"
out="$stage/canfar"
work="/scratch/src/$run_id"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'err=$?; printf "{\"exit_code\":%d}\n" "$err" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
mkdir -p "$TMPDIR"
for name in harness "$native"; do tar -xzf "$stage/$name.tar.gz" -C "$work"; done
(cd "$work/$native" && sha256sum -c SHA256SUMS)
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_visit_transfer \
    --ingestion "$work/$native/ingestion.json" --geometry "$stage/$geometry" \
    --library "$stage/F277W.nrcb5.psf" --optics "$stage/f277w-stsci.fits" \
    --prior "$stage/transfer-prior.json" --out "$out/visit-transfer.json" "$@"
(cd "$out" && sha256sum visit-transfer.json > output-SHA256SUMS)
