#!/usr/bin/env bash
# Compare native detector ePSFs from a frozen, separately staged CANFAR bundle.
set -euo pipefail

run_id=${1:?usage: run_psf_lmc_spatial.sh RUN_ID}
[[ "$run_id" =~ ^psf-lmc-[0-9]{8}-[0-9]{6}-spatial$ ]]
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
pixi run --as-is -e bench install-subject "$stage/torchsky.tar.gz"
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_lmc_spatial \
    --ingestion "$work/lmc-native/ingestion.json" --out "$out/lmc-spatial.json"
cd "$out"
sha256sum lmc-spatial.json > output-SHA256SUMS
sha256sum -c output-SHA256SUMS
