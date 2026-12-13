#!/usr/bin/env bash
set -euo pipefail
run_id=${1:?usage: run_psf_megacam_focal_plane.sh RUN_ID}
[[ "$run_id" =~ ^psf-megacam-[0-9]{8}-[0-9]{6}$ ]]
stage="/arc/projects/ots/torchsky-runs/$run_id"
work="/scratch/src/$run_id"
out="$stage/canfar"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'rc=$?; printf "{\"exit_code\":%d}\n" "$rc" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONPATH
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/matplotlib" PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/source-identities.json" "$out/"
tar -xzf "$stage/harness.tar.gz" -C "$work"
tar -xzf "$stage/peers.tar.gz" -C "$work"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$stage/torchsky.tar.gz"
"${run[@]}" -m pip install --no-deps --no-index "$work/peers"/*.whl
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.bench_psf_megacam_focal_plane \
    --image "$stage/2784453p.fits.fz" --gaia "$stage/gaia.csv" --out "$out/score.json"
(cd "$out" && sha256sum score.json dependencies.json canfar-job.json > output-SHA256SUMS)
