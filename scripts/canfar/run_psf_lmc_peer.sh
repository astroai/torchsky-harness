#!/usr/bin/env bash
# Run the matched native LMC comparison from staged data and sources.
set -euo pipefail

usage="usage: run_psf_lmc_peer.sh RUN_ID [--compare-spatial] [--compare-stationary-start] [--spatial-regularization WEIGHT] [--compare-visit-adaptation] [--scene-transfer-product BASENAME] [--development-product BASENAME | --evaluation-product BASENAME]"
run_id=${1:?$usage}
shift
[[ "$run_id" =~ ^psf-lmc-[0-9]{8}-[0-9]{6}(-[a-z0-9]+)?$ ]]
comparison_args=("$@")
while (( $# )); do
    case "$1" in
        --compare-spatial|--compare-stationary-start|--compare-visit-adaptation) shift ;;
        --spatial-regularization|--development-product|--evaluation-product|--scene-transfer-product)
            if (( $# < 2 )) || [[ "$2" == --* ]]; then
                printf '%s\n' "$usage" >&2
                exit 2
            fi
            shift 2
            ;;
        *) printf '%s\n' "$usage" >&2; exit 2 ;;
    esac
done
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
export MPLCONFIGDIR="$work/matplotlib" TMPDIR="$work/tmp"
export PIXI_CACHE_DIR="$work/pixi-cache" PIP_CACHE_DIR="$work/pip-cache"
export CMAKE_BUILD_PARALLEL_LEVEL=4
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
printf '{"run":"%s","host":"%s","started_utc":"%s","arch":"%s"}\n' \
    "$run_id" "$(hostname)" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
tar -xzf "$stage/harness.tar.gz" -C "$work"
tar -xzf "$stage/lmc-native.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-deps --no-build-isolation -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
wheel=("$stage"/photutils-*.whl)
[[ "${#wheel[@]}" -eq 1 && -f "${wheel[0]}" ]]
"${run[@]}" -m pip install --no-deps --no-index "${wheel[0]}"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_lmc_photutils \
    --ingestion "$work/lmc-native/ingestion.json" \
    --photutils-wheel "${wheel[0]}" --out "$out/lmc-peer.json" "${comparison_args[@]}"
cd "$out"
sha256sum lmc-peer.json > output-SHA256SUMS
sha256sum -c output-SHA256SUMS
