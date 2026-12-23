#!/bin/zsh
# Short attribution probes of 24 Nov 2026 (same settings as launch_os4.sh, plus a noise-only run): which switch changes the first steps.
# Usage: zsh launch_os4.sh <minutes> [name ...]     (no names = all eight)
# Every job: 1 GPU, torchsky source 0d2e56db (branch onesky), runner run_library_fit_v14.py, job script run_job_v3.sh, seed 0.
MIN=${1:?minutes}; shift
SRC=torchsky-0d2e56db.tar.gz
P=/arc/projects/ots/adass2026
# shared by every job: new renderer, kernel started from the official point-source images, registration by cross-correlation
BASE="--internal direct_compact:1 --internal warm_kernel_steps:4000 --internal coarse_reg:xcorr --internal ckpt_kernel:1 --internal dilation_stop:5 --budget-min $MIN --seed 0"
SM="--splits $P/scripts/onesky_v3/splits_SMACS_cross.json --reference-instrument 0 --internal coarse_reg_radius:1.5 --kernel-start $P/psflib/v1/nircam_epsf.npz --kernel-start-wfc3ir $P/psflib/v1/wfc3ir_epsf.npz"
LM="--splits $P/scripts/onesky_v3/splits_LMC_noodd.json --internal coarse_reg_reference:visit --internal coarse_reg_radius:3 --internal coarse_reg_refused:visit --kernel-start $P/psflib/v1/nircam_epsf.npz"
STATE="--internal state_dim:16"
NOISE="--model-noise 1 --internal noise_poisson:1"
typeset -A FIELD ARGS
# SMACS: JWST NIRCam (six filters) and HST WFC3/IR (four filters) together, 158 training and 39 held-out exposures
FIELD[p2_smacs_ctrl]=SMACS;      ARGS[p2_smacs_ctrl]="$SM $BASE"
FIELD[p2_smacs_lat]=SMACS;       ARGS[p2_smacs_lat]="$SM $BASE --internal item_latents:6"
FIELD[p2_smacs_state]=SMACS;     ARGS[p2_smacs_state]="$SM $BASE $STATE"
FIELD[p2_smacs_lat_state]=SMACS; ARGS[p2_smacs_lat_state]="$SM $BASE --internal item_latents:6 $STATE"
FIELD[p2_smacs_noise]=SMACS;     ARGS[p2_smacs_noise]="$SM $BASE $NOISE"
FIELD[p2_smacs_full]=SMACS;      ARGS[p2_smacs_full]="$SM $BASE --internal item_latents:6 $STATE $NOISE"
# LMC: NIRCam, six filters, 28 visits on eight dates, the bad exposure removed; 212 training and 20 held-out exposure files
FIELD[p2_lmc_ctrl]=LMC;          ARGS[p2_lmc_ctrl]="$LM $BASE"
FIELD[p2_lmc_lat_state]=LMC;     ARGS[p2_lmc_lat_state]="$LM $BASE --internal item_latents:4 $STATE"
FIELD[p2_lmc_full]=LMC;          ARGS[p2_lmc_full]="$LM $BASE --internal item_latents:4 $STATE $NOISE"
ORDER=(p2_smacs_full p2_lmc_full p2_smacs_ctrl p2_lmc_ctrl p2_smacs_lat_state p2_lmc_lat_state p2_smacs_lat p2_smacs_state)
[ $# -gt 0 ] && ORDER=("$@")
for r in $ORDER; do
  out=$(~/cadcenv/bin/canfar create headless images.canfar.net/astroai/base:latest -n "${r//_/-}" -c 8 -m 64 -g 1 -e RUN="$r" -e TSKY_SRC=$SRC \
        -e PY=run_library_fit_v14.py -e SPLIT=dither -e FIELD="${FIELD[$r]}" -e SCORE=0 -e "ARGS=${ARGS[$r]}" -- bash $P/scripts/onesky_v3/run_job_v3.sh 2>&1 | tail -1)
  echo "$r: $out"
done
date -u +%FT%TZ
