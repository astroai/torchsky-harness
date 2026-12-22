#!/usr/bin/env bash
# Compare Torch and pyKLIP forward modelling on the frozen VLT/NACO inputs.
set -euo pipefail
run_id=${1:?usage: run_psf_direct_imaging_naco.sh RUN_ID}
[[ "$run_id" =~ ^psf-naco-[0-9]{8}-[0-9]{6}$ ]]
stage="/arc/projects/ots/torchsky-runs/$run_id"
base="/arc/projects/ots/torchsky-runs/psf-visit-20261205-161341"
work="/scratch/src/$run_id"
out="$stage/canfar"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'status=$?; printf "{\"exit_code\":%d,\"finished_utc\":\"%s\"}\n" "$status" "$(date -u +%FT%TZ)" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONPATH
export TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache" MPLCONFIGDIR="$work/matplotlib" CMAKE_BUILD_PARALLEL_LEVEL=2
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
(cd "$stage" && sha256sum -c SHA256SUMS)
sha256sum "$base/torchsky.tar.gz" "$base/harness.tar.gz" > "$out/source-SHA256SUMS"
cp "$stage/SHA256SUMS" "$out/input-SHA256SUMS"
tar -xzf "$base/harness.tar.gz" -C "$work"
cd "$work/harness"
cp "$stage"/bench_psf_direct_imaging*.py benchmarks/
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$base/torchsky.tar.gz"
"${run[@]}" -m pip install --no-index --no-deps "$stage"/*.whl
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_direct_imaging_naco --inputs "$stage" --output "$out/vlt-naco.json"
(cd "$out" && sha256sum vlt-naco.json dependencies.json input-SHA256SUMS source-SHA256SUMS canfar-job.json > output-SHA256SUMS && sha256sum -c output-SHA256SUMS)
