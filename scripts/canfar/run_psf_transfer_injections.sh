#!/usr/bin/env bash
# Evaluate the frozen LMC-trained corrections on the common forced M92 injections.
set -euo pipefail
run_id=${1:?usage: run_psf_transfer_injections.sh RUN_ID TRANSFER_RUN_ID}
transfer_id=${2:?frozen transfer run required}
[[ "$run_id" =~ ^psf-transfer-[0-9]{8}-[0-9]{6}-injections$ && "$transfer_id" =~ ^psf-transfer-[0-9]{8}-[0-9]{6}$ ]]
root=/arc/projects/ots/torchsky-runs
stage="$root/$run_id"
out="$stage/canfar"
work="/scratch/src/$run_id"
source="$root/$transfer_id/canfar"
injections="$root/psf-m92-20261204-025000-injections/canfar"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'err=$?; printf "{\"exit_code\":%d}\n" "$err" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","started_utc":"%s","arch":"%s","transfer_run":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" "$transfer_id" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
(cd "$source" && sha256sum -c output-SHA256SUMS)
(cd "$injections/pairs" && grep -E ' (control/[^/]+|injected/[^/]+|forced/[^/]+|truth.json)$' "$injections/output-SHA256SUMS" | sha256sum -c -)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
cp "$source/output-SHA256SUMS" "$out/input-transfer-SHA256SUMS"
cp "$injections/output-SHA256SUMS" "$out/input-injection-SHA256SUMS"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
mkdir -p "$TMPDIR"
tar -xzf "$stage/harness.tar.gz" -C "$work"
tar -xzf "$stage/prior-recovery.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_m92_transfer_injections \
    --control "$injections/pairs/control/ingestion.json" --injected "$injections/pairs/injected/ingestion.json" \
    --geometry "$stage/patch-geometry.json" --library "$stage/F277W.nrcb5.psf" \
    --targets "$injections/pairs/forced/targets.csv" --nuisance "$stage/nuisance.csv" \
    --transfer-result "$source/transfer.json" --truth "$injections/pairs/truth.json" \
    --recovery "$work/prior-recovery/recovery.json" --out "$out/transfer-injections.json"
(cd "$out" && sha256sum transfer-injections.json > output-SHA256SUMS)
