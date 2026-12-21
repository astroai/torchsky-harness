#!/bin/zsh
# The long fits of 24 Nov 2026: one latent sky rendered through each exposure's environment (onesky.md 2.11), with controls at equal time.
# Usage: zsh launch_os4.sh <minutes> [name ...]     (no names = all nine)
# Every job: 1 GPU, runner run_library_fit_v14.py, job script run_job_v3.sh, seed 0.
# Source: os4_smacs_ctrl, os4_lmc_ctrl and os4_smacs_state were launched at 19:07 UTC from torchsky-0d2e56db.tar.gz; the six fits with
# latents, launched after, from 06b4d127 (one commit later: the decoder runs on the items of a window only; same numbers, less memory).
# LAT: the start-up fit of the latents runs 3000 steps instead of the default 400 (on a real fitted sky 400 steps left 18% rms on the
# main coefficients, 3000 steps 10%; with 11 latents, as many as a spectrum has free shape numbers, 1%).
MIN=${1:?minutes}; shift
SRC=torchsky-06b4d127.tar.gz
P=/arc/projects/ots/adass2026
# shared by every job: new renderer, kernel started from the official point-source images, registration by cross-correlation
BASE="--internal direct_compact:1 --internal warm_kernel_steps:4000 --internal coarse_reg:xcorr --internal ckpt_kernel:1 --internal dilation_stop:5 --budget-min $MIN --seed 0"
SM="--splits $P/scripts/onesky_v3/splits_SMACS_cross.json --reference-instrument 0 --internal coarse_reg_radius:1.5 --kernel-start $P/psflib/v1/nircam_epsf.npz --kernel-start-wfc3ir $P/psflib/v1/wfc3ir_epsf.npz"
LM="--splits $P/scripts/onesky_v3/splits_LMC_noodd.json --internal coarse_reg_reference:visit --internal coarse_reg_radius:3 --internal coarse_reg_refused:visit --kernel-start $P/psflib/v1/nircam_epsf.npz"
STATE="--internal state_dim:16"
LAT="--internal item_latent_fit_steps:3000"
NOISE="--model-noise 1 --internal noise_poisson:1"
typeset -A FIELD ARGS
# SMACS: JWST NIRCam (six filters) and HST WFC3/IR (four filters) together, 158 training and 39 held-out exposures
FIELD[os4_smacs_ctrl]=SMACS;      ARGS[os4_smacs_ctrl]="$SM $BASE"
FIELD[os4_smacs_lat]=SMACS;       ARGS[os4_smacs_lat]="$SM $BASE $LAT --internal item_latents:6"
FIELD[os4_smacs_lat11]=SMACS;     ARGS[os4_smacs_lat11]="$SM $BASE $LAT --internal item_latents:11"
FIELD[os4_smacs_state]=SMACS;     ARGS[os4_smacs_state]="$SM $BASE $STATE"
FIELD[os4_smacs_lat_state]=SMACS; ARGS[os4_smacs_lat_state]="$SM $BASE $LAT --internal item_latents:6 $STATE"
FIELD[os4_smacs_full]=SMACS;      ARGS[os4_smacs_full]="$SM $BASE $LAT --internal item_latents:6 $STATE $NOISE"
# LMC: NIRCam, six filters, 28 visits on eight dates, the bad exposure removed; 212 training and 20 held-out exposure files
FIELD[os4_lmc_ctrl]=LMC;          ARGS[os4_lmc_ctrl]="$LM $BASE"
FIELD[os4_lmc_lat_state]=LMC;     ARGS[os4_lmc_lat_state]="$LM $BASE $LAT --internal item_latents:4 $STATE"
FIELD[os4_lmc_full]=LMC;          ARGS[os4_lmc_full]="$LM $BASE $LAT --internal item_latents:4 $STATE $NOISE"
ORDER=(os4_smacs_full os4_lmc_full os4_smacs_ctrl os4_lmc_ctrl os4_smacs_lat_state os4_lmc_lat_state os4_smacs_lat os4_smacs_state os4_smacs_lat11)
[ $# -gt 0 ] && ORDER=("$@")
for r in $ORDER; do
  out=$(~/cadcenv/bin/canfar create headless images.canfar.net/astroai/base:latest -n "${r//_/-}" -c 8 -m 64 -g 1 -e RUN="$r" -e TSKY_SRC=$SRC \
        -e PY=run_library_fit_v14.py -e SPLIT=dither -e FIELD="${FIELD[$r]}" -e "ARGS=${ARGS[$r]}" -- bash $P/scripts/onesky_v3/run_job_v3.sh 2>&1 | tail -1)
  echo "$r: $out"
done
date -u +%FT%TZ
