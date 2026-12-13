#!/usr/bin/env bash
# Train only on the frozen LMC exposures and transfer the PSF to M92.
set -euo pipefail
run_id=${1:?usage: run_psf_native_transfer.sh RUN_ID}
[[ "$run_id" =~ ^psf-transfer-[0-9]{8}-[0-9]{6}$ ]]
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
for name in harness lmc-native m92-native; do tar -xzf "$stage/$name.tar.gz" -C "$work"; done
(cd "$work/lmc-native" && sha256sum -c SHA256SUMS)
(cd "$work/m92-native" && sha256sum -c SHA256SUMS)
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_native_transfer \
    --lmc "$work/lmc-native/ingestion.json" --lmc-geometry "$stage/lmc-geometry.json" \
    --m92 "$work/m92-native/ingestion.json" \
    --m92-scene "$stage/m92-halo.json" --library "$stage/F277W.nrcb5.psf" \
    --optics "$stage/f277w-stsci.fits" --out "$out/transfer.json"
(cd "$out" && sha256sum transfer.json > output-SHA256SUMS)
