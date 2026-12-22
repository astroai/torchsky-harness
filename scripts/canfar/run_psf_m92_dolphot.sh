#!/usr/bin/env bash
# Run the DOLPHOT NIRCam baseline on the original, unresampled F277W fit dithers.
set -euo pipefail

run_id=${1:?usage: run_psf_m92_dolphot.sh RUN_ID}
[[ "$run_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-dolphot$ ]]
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

export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$work/images"
printf '{"run":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
cp "$stage/SHA256SUMS" "$stage/photsec.txt" "$stage/fit-products.tsv" \
    "$stage/source-identities.json" "$stage/m92-inputs.json" "$out/"
cd "$work"
tar -xzf "$stage/dolphot3.1.tar.gz"
tar -xzf "$stage/dolphot3.1.NIRCAM.tar.gz"
tar -xzf "$stage/nircam_F277W.tar.gz"
cp dolphot2.0/nircam/data/F277W.*.psf dolphot3.1/nircam/data/
gcc --version > "$out/compiler.txt"
# The upstream recursive make targets share fits_lib.o without a parallel dependency.
if ! make -C dolphot3.1 USENIRCAM=1 > "$out/build.log" 2>&1; then
    tail -40 "$out/build.log"
    exit 1
fi
export PATH="$work/dolphot3.1/bin:$PATH"

cd images
mapfile -t sources < "$stage/fit-products.tsv"
[[ ${#sources[@]} -eq 2 ]]
images=()
for row in "${sources[@]}"; do
    IFS=$'\t' read -r uri digest <<< "$row"
    image=${uri##*/}
    [[ "$uri" == "mast:JWST/product/$image" && "$image" =~ ^jw01334001001_02101_0000[12]_nrcblong_cal\.fits$ ]]
    if [[ -f "$stage/$image" ]]; then
        cp "$stage/$image" "$image"
    else
        curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 \
            --max-time 180 "https://mast.stsci.edu/api/v0.1/Download/file?uri=$uri" -o "$image"
    fi
    printf '%s  %s\n' "$digest" "$image" | sha256sum -c -
    images+=("${image%.fits}")
    nircammask "$image"
    calcsky "${image%.fits}" 10 25 -64 2.25 2.00
    [[ -s "${image%.fits}.sky.fits" ]]
done

read -r xmin ymin xmax ymax < "$stage/photsec.txt"
cat > "$out/m92.param" <<EOF
Nimg = 2
img1_file = ${images[0]}
img2_file = ${images[1]}
photsec = 1 1 $xmin $ymin $xmax $ymax
UseWCS = 2
Align = 2
FitSky = 2
img_RAper = 3
img_RChi = 2.0
img_RSky = 15 35
img_RSky2 = 4 10
img_RPSF = 15
img_apsky = 20 35
SkipSky = 1
SkySig = 2.25
PSFPhot = 1
PSFPhotIt = 2
PSFres = 1
InterpPSFlib = 1
NIRCAMvega = 0
ApCor = 1
SecondPass = 5
SigFindMult = 0.85
MaxIT = 25
NoiseMult = 0.10
FSat = 0.999
Force1 = 0
RCentroid = 1
PosStep = 0.25
RCombine = 1.5
SigPSF = 5.0
EOF
dolphot m92 -p"$out/m92.param" > "$out/m92.log" 2>&1
[[ -s m92 && -s m92.columns && -s m92.info ]]
cp m92 m92.columns m92.info "$out/"
cd "$out"
wc -l m92
sha256sum m92 m92.columns m92.info m92.param > output-SHA256SUMS
sha256sum -c output-SHA256SUMS
