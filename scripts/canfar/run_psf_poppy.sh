#!/usr/bin/env bash
# Run PSF benchmarks from a staged torchsky-harness snapshot.
set -euo pipefail

run_id=${1:?usage: run_psf_poppy.sh RUN_ID [fraunhofer|wide-field|gpu-scale|exact-gpu|motion-scale]}
mode=${2:-fraunhofer}
[[ "$run_id" =~ ^psf-(poppy|gpu)-[0-9]{8}-[0-9]{6}(-[a-z0-9]+)?$ ]]
case "$mode" in fraunhofer|wide-field) environment=bench ;; gpu-scale|exact-gpu|motion-scale) environment=cuda-bench ;; *) exit 2 ;; esac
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
printf '{"run":"%s","mode":"%s","host":"%s","started_utc":"%s","arch":"%s"}\n' \
    "$run_id" "$mode" "$(hostname)" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONPATH
export MPLCONFIGDIR="$work/matplotlib" TMPDIR="$work/tmp"
export PIXI_CACHE_DIR="$work/pixi-cache" PIP_CACHE_DIR="$work/pip-cache"
export CMAKE_BUILD_PARALLEL_LEVEL=4
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
tar -xzf "$stage/harness.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e "$environment"
run=(pixi run --as-is -e "$environment" -- python)
"${run[@]}" -m pip install --no-deps --no-build-isolation -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
if [[ "$environment" == cuda-bench ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/gpu.csv"
    "${run[@]}" -m pip list --format=json > "$out/dependencies.json"
    if [[ "$mode" == exact-gpu ]]; then
        "${run[@]}" -m benchmarks.bench_poppy_fresnel --out "$out/gpu-scale.json" --device cuda --scale-only
    elif [[ "$mode" == motion-scale ]]; then
        "${run[@]}" -m benchmarks.bench_psf_motion_scale --out "$out/gpu-scale.json" --device cuda --profile scale
    else
        "${run[@]}" -m benchmarks.bench_psf_device_scale --out "$out/gpu-scale.json" --device cuda --profile scale
    fi
    cd "$out"
    sha256sum gpu-scale.json gpu.csv > output-SHA256SUMS
    sha256sum -c output-SHA256SUMS
    exit 0
fi
"${run[@]}" -m pip install --no-deps --no-index "$stage/poppy-1.2.1-py3-none-any.whl"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
if [[ "$mode" == wide-field ]]; then
    "${run[@]}" -m benchmarks.bench_poppy_wide_field --out "$out/wide-field.json" \
        --poppy-wheel "$stage/poppy-1.2.1-py3-none-any.whl"
    cd "$out"
    sha256sum wide-field.json > output-SHA256SUMS
    sha256sum -c output-SHA256SUMS
    exit 0
fi
"${run[@]}" -m benchmarks.bench_poppy_fraunhofer --out "$out/comparison" \
    --poppy-wheel "$stage/poppy-1.2.1-py3-none-any.whl"
"${run[@]}" -m benchmarks.score_psf_campaign --runs "$out/comparison/runs.json" \
    --case optical_propagation --tool poppy --track fraunhofer_common_grid \
    --json-out "$out/score.json"
cd "$out"
find comparison -type f -print0 | sort -z | xargs -0 sha256sum > output-SHA256SUMS
sha256sum score.json >> output-SHA256SUMS
sha256sum -c output-SHA256SUMS
