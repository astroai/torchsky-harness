#!/usr/bin/env bash
# Matched blind and fixed-position DOLPHOT on already-generated M92 CALs.
set -euo pipefail
run_id=${1:?usage: run_psf_m92_injected_dolphot.sh RUN_ID INJECTION_RUN_ID}
inject_id=${2:?injection run required}
[[ "$run_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injected-dolphot$ ]]
[[ "$inject_id" =~ ^psf-m92-[0-9]{8}-[0-9]{6}-injections$ ]]
root=/arc/projects/ots/torchsky-runs
stage="$root/$run_id"
input="$root/$inject_id/canfar"
assets="$root/psf-m92-20261203-210640-dolphot"
out="$stage/canfar"
work="/scratch/src/$run_id"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'err=$?; printf "{\"exit_code\":%d}\n" "$err" > "$out/exit-status.json"' EXIT
printf '{"run":"%s","injected_inputs":"%s","started_utc":"%s","arch":"%s"}\n' "$run_id" "$inject_id" "$(date -u +%FT%TZ)" "$(uname -m)" > "$out/canfar-job.json"
(cd "$stage" && sha256sum -c SHA256SUMS)
(cd "$input/pairs" && sha256sum -c "$input/output-SHA256SUMS")
cp "$stage/SHA256SUMS" "$out/"
cp "$input/output-SHA256SUMS" "$out/input-SHA256SUMS"
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$work"
cd "$work"
for archive in dolphot3.1.tar.gz dolphot3.1.NIRCAM.tar.gz nircam_F277W.tar.gz; do
    (cd "$assets" && awk -v file="$archive" '$2 == file' SHA256SUMS | sha256sum -c -)
    tar -xzf "$assets/$archive"
done
cp dolphot2.0/nircam/data/F277W.*.psf dolphot3.1/nircam/data/
gcc --version > "$out/compiler.txt"
if ! make -C dolphot3.1 USENIRCAM=1 > "$out/build.log" 2>&1; then
    tail -40 "$out/build.log"
    exit 1
fi
export PATH="$work/dolphot3.1/bin:$PATH"

# Preserve the previous native image parameters and identical image basenames.
cp "$stage/native-param.txt" "$out/native-param.txt"
for mode in control injected; do
    mkdir "$work/$mode" "$out/$mode"
    cd "$work/$mode"
    for index in 1 2; do
        img="jw01334001001_02101_0000${index}_nrcblong_cal"
        cp "$input/pairs/$mode/images/$img.fits" .
        nircammask "$img.fits"
        calcsky "$img" 10 25 -64 2.25 2.00
    done
    dolphot m92-blind -p"$stage/native-param.txt" > "$out/$mode/blind.log" 2>&1
    [[ -s m92-blind && -s m92-blind.columns && -s m92-blind.info ]]
    cp m92-blind m92-blind.columns m92-blind.info "$out/$mode/"
done

# Warm-start solves photometry at fixed coordinates using the corresponding
# blind run's alignment, aperture corrections and calibrated PSF residuals.
# Both fitters receive the same targets and pristine nuisance positions.
awk -F, '
FNR == 1 {next}
NR == FNR {n++; x[n]=$2; y[n]=$3; printf "1 1 %.9f %.9f 1 99\n", $2+.5, $3+.5; next}
{outside=1; for(i=1;i<=n;i++) {dx=$2-x[i]; dy=$3-y[i]; if(dx*dx+dy*dy<=.25) {outside=0;break}}
 if(outside) printf "1 1 %.9f %.9f 1 99\n", $2+.5, $3+.5}
' "$input/pairs/forced/targets.csv" "$stage/nuisance.csv" > "$work/positions.xyt"
cp "$input/pairs/forced/targets.csv" "$work/positions.xyt" "$out/"
for mode in control injected; do
    cd "$work/$mode"
    cp "$stage/native-param.txt" "$out/$mode/forced.param"
    printf '\nxytfile = %s\nUsePhot = m92-blind\n' "$work/positions.xyt" >> "$out/$mode/forced.param"
    dolphot m92-forced -p"$out/$mode/forced.param" > "$out/$mode/forced.log" 2>&1
    [[ -s m92-forced ]]
    cp m92-forced "$out/$mode/"
    if [[ -s m92-forced.columns ]]; then
        cp m92-forced.columns "$out/$mode/"
    else
        [[ "$(awk 'NR==1{print NF}' m92-forced)" == "$(awk 'NR==1{print NF}' m92-blind)" ]]
        cp m92-blind.columns "$out/$mode/m92-forced.columns"
    fi
done
(cd "$out" && sha256sum control/m92-{blind,forced}{,.columns} injected/m92-{blind,forced}{,.columns} positions.xyt > output-SHA256SUMS)
