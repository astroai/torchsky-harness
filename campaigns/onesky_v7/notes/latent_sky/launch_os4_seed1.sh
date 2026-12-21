#!/bin/zsh
# 25 Nov 2026: a second seed (seed 1) of two of the 12-hour SMACS fits of 24 Nov, to measure how much the held-out score moves from seed to
# seed: the control (12 free coefficients per item) and 6 latents + instrument state. Asked by Seb ("Launch seeds").
# Everything but the seed is as in launch_os4.sh: same runner, job script, splits (the held-out exposures are the same) and, for each fit,
# the same source archive as its first seed (control: 0d2e56db; latents + state: 06b4d127).
# Usage: zsh launch_os4_seed1.sh [minutes]     (default 720)
MIN=${1:-720}
P=/arc/projects/ots/adass2026
BASE="--internal direct_compact:1 --internal warm_kernel_steps:4000 --internal coarse_reg:xcorr --internal ckpt_kernel:1 --internal dilation_stop:5 --budget-min $MIN --seed 1"
SM="--splits $P/scripts/onesky_v3/splits_SMACS_cross.json --reference-instrument 0 --internal coarse_reg_radius:1.5 --kernel-start $P/psflib/v1/nircam_epsf.npz --kernel-start-wfc3ir $P/psflib/v1/wfc3ir_epsf.npz"
STATE="--internal state_dim:16"
LAT="--internal item_latent_fit_steps:3000"
typeset -A SRC ARGS
SRC[os4_smacs_ctrl_s1]=torchsky-0d2e56db.tar.gz;      ARGS[os4_smacs_ctrl_s1]="$SM $BASE"
SRC[os4_smacs_lat_state_s1]=torchsky-06b4d127.tar.gz; ARGS[os4_smacs_lat_state_s1]="$SM $BASE $LAT --internal item_latents:6 $STATE"
for r in os4_smacs_ctrl_s1 os4_smacs_lat_state_s1; do
  out=$(~/cadcenv/bin/canfar create headless images.canfar.net/astroai/base:latest -n "${r//_/-}" -c 8 -m 64 -g 1 -e RUN="$r" -e TSKY_SRC=${SRC[$r]} \
        -e PY=run_library_fit_v14.py -e SPLIT=dither -e FIELD=SMACS -e "ARGS=${ARGS[$r]}" -- bash $P/scripts/onesky_v3/run_job_v3.sh 2>&1 | tail -1)
  echo "$r: $out"
done
date -u +%FT%TZ
