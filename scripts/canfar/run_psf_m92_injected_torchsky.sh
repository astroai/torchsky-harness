#!/usr/bin/env bash
# Fit paired M92 injection and control pixels without passing truth to workers.
set -euo pipefail
run_id=${1:?usage: run_psf_m92_injected_torchsky.sh RUN_ID INJECTION_RUN_ID}
inject_id=${2:?injection run required}
[[ "$run_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injected-torchsky$ ]]
[[ "$inject_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injections$ ]]
root=/arc/projects/ots/torchsky-runs
stage="$root/$run_id"
input="$root/$inject_id/canfar"
out="$stage/canfar"
work="/scratch/src/$run_id"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'err=$?; printf "{\"exit_code\":%d}\n" "$err" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","injected_inputs":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$inject_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
(cd "$input/pairs" && grep -E ' (control/[^/]+|injected/[^/]+|forced/[^/]+)$' "$input/output-SHA256SUMS" | sha256sum -c -)
cp "$stage/SHA256SUMS" "$out/"
cp "$input/output-SHA256SUMS" "$out/input-SHA256SUMS"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
mkdir -p "$TMPDIR"
tar -xzf "$stage/harness.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-deps --no-build-isolation -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
common=(--geometry "$stage/patch-geometry.json" --library "$stage/F277W.nrcb5.psf")
pids=()
for mode in control injected; do
    mkdir "$out/$mode"
    (
        "${run[@]}" -m benchmarks.bench_psf_m92_injected "${common[@]}" \
          --ingestion "$input/pairs/$mode/ingestion.json" --out "$out/$mode/blind.json"
        "${run[@]}" -m benchmarks.bench_psf_m92_injected "${common[@]}" \
          --ingestion "$input/pairs/$mode/ingestion.json" --out "$out/$mode/forced.json" \
          --targets "$input/pairs/forced/targets.csv" --nuisance "$stage/nuisance.csv"
    ) > "$out/$mode/fit.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if [[ "$rc" != 0 ]]; then
    tail -15 "$out/control/fit.log" "$out/injected/fit.log"
    exit "$rc"
fi
(cd "$out" && sha256sum {control,injected}/{blind,forced}.json > output-SHA256SUMS)
