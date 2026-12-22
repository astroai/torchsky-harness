#!/usr/bin/env bash
# Fit the same two nominal M92 dithers on native detector pixels.
set -euo pipefail

run_id=${1:?usage: run_psf_m92_native.sh RUN_ID [--max-sources N | --diagnose | --wings | --halo]}
shift
[[ "$run_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-native$ ]]
[[ "$#" -eq 0 || ( "$#" -eq 2 && "$1" == --max-sources && "$2" =~ ^[1-9][0-9]*$ ) || ( "$#" -eq 1 && ( "$1" == --diagnose || "$1" == --wings || "$1" == --halo ) ) ]]
stage="/arc/projects/ots/torchsky-runs/$run_id"
out="$stage/canfar"
work="/scratch/src/$run_id"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
on_exit() {
    local rc=$?
    printf '{"exit_code":%d,"finished_utc":"%s"}\n' "$rc" "$(date -u +%FT%TZ)" > "$out/.exit-status.tmp"
    mv "$out/.exit-status.tmp" "$out/exit-status.json"
}
trap on_exit EXIT

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONPATH
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/matplotlib"
export PIXI_CACHE_DIR="$work/pixi-cache" PIP_CACHE_DIR="$work/pip-cache"
export CMAKE_BUILD_PARALLEL_LEVEL=4
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
printf '{"run":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
tar -xzf "$stage/harness.tar.gz" -C "$work"
tar -xzf "$stage/m92-native.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-deps --no-build-isolation -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
product="m92-native.json"
module=benchmarks.bench_psf_m92_native
case "${1:-}" in
    --diagnose)
        product="m92-support.json"
        set -- --diagnose "$stage/m92-fit.json"
        ;;
    --wings)
        module=benchmarks.bench_psf_m92_wings
        product="m92-wings.json"
        set -- --library "$stage/F277W.nrcb5.psf"
        ;;
    --halo)
        module=benchmarks.bench_psf_m92_halo
        product="m92-halo.json"
        set -- --library "$stage/F277W.nrcb5.psf" --geometry "$work/m92-native/patch-geometry.json"
        ;;
esac
"${run[@]}" -m "$module" \
    --ingestion "$work/m92-native/ingestion.json" --out "$out/$product" "$@"
cd "$out"
sha256sum "$product" > output-SHA256SUMS
sha256sum -c output-SHA256SUMS
