#!/usr/bin/env bash
# Stage one matched set of control and injected M92 photometry inputs.
set -euo pipefail
run_id=${1:?usage: run_psf_m92_injections.sh RUN_ID [CAL_INPUT_RUN_ID]}
[[ "$run_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injections$ ]]
cal_id=${2:-$run_id}
[[ "$cal_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injections$ ]]
root=/arc/projects/ots/torchsky-runs
stage="$root/$run_id"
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
tar -xzf "$stage/harness.tar.gz" -C "$work"
tar -xzf "$stage/m92-native.tar.gz" -C "$work"
cal_root="$root/$cal_id/cal"
if [[ ! -d "$cal_root" ]]; then
    cal_root="$work/cal"
    mkdir "$cal_root"
    while IFS=$'\t' read -r uri digest; do
        name=${uri##*/}
        [[ "$uri" == "mast:JWST/product/$name" && "$name" =~ ^jw01334001001_02101_0000[124]_nrcblong_cal\.fits$ ]]
        curl --fail --silent --show-error --location --retry 1 --connect-timeout 15 --max-time 90 \
            "https://mast.stsci.edu/api/v0.1/Download/file?uri=$uri" -o "$cal_root/$name"
    done < "$stage/products.tsv"
fi
while IFS=$'\t' read -r uri digest; do
    printf '%s  %s\n' "$digest" "$cal_root/${uri##*/}" | sha256sum -c -
done < "$stage/products.tsv"
cd "$work/harness"
pixi install --locked -e bench
run=(pixi run --as-is -e bench -- python)
wheels=("$stage"/torchfits-1.4.0rc4-*.whl)
[[ ${#wheels[@]} == 1 ]]
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" -m pip install --force-reinstall --no-deps "${wheels[0]}"
"${run[@]}" -m pip list --format=json > "$out/dependencies.json"
"${run[@]}" -m benchmarks.stage_psf_m92_injections \
    --input-dir "$cal_root" --ingestion "$work/m92-native/ingestion.json" \
    --geometry "$work/m92-native/patch-geometry.json" \
    --reference "$stage/f277w-stsci.fits" --out "$work/pairs"
mv "$work/pairs" "$out/"
(cd "$out/pairs" && find control injected forced truth.json -type f -print0 | sort -z | xargs -0 sha256sum > "$out/output-SHA256SUMS")
