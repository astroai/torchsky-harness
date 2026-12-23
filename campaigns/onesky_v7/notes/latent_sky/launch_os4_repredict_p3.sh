#!/bin/zsh
# 25 Nov 2026: the two fits weighted by the model's noise (os4_smacs_full, os4_lmc_full) predicted again from their saved fits, with the
# held-out stripes weighted by the model's noise (torchsky c24a66ab, then c686d2bc: third prediction, p3). No fitting: --load-fit. New run names, nothing overwritten.
SRC=torchsky-c686d2bc.tar.gz
P=/arc/projects/ots/adass2026
BASE="--internal direct_compact:1 --internal warm_kernel_steps:4000 --internal coarse_reg:xcorr --internal ckpt_kernel:1 --internal dilation_stop:5 --budget-min 720 --seed 0"
SM="--splits $P/scripts/onesky_v3/splits_SMACS_cross.json --reference-instrument 0 --internal coarse_reg_radius:1.5 --kernel-start $P/psflib/v1/nircam_epsf.npz --kernel-start-wfc3ir $P/psflib/v1/wfc3ir_epsf.npz"
LM="--splits $P/scripts/onesky_v3/splits_LMC_noodd.json --internal coarse_reg_reference:visit --internal coarse_reg_radius:3 --internal coarse_reg_refused:visit --kernel-start $P/psflib/v1/nircam_epsf.npz"
STATE="--internal state_dim:16"
LAT="--internal item_latent_fit_steps:3000"
NOISE="--model-noise 1 --internal noise_poisson:1"
typeset -A FIELD ARGS
FIELD[os4_smacs_full_p3]=SMACS; ARGS[os4_smacs_full_p3]="$SM $BASE $LAT --internal item_latents:6 $STATE $NOISE --load-fit $P/onesky_v3/os4_smacs_full/fit"
FIELD[os4_lmc_full_p3]=LMC;     ARGS[os4_lmc_full_p3]="$LM $BASE $LAT --internal item_latents:4 $STATE $NOISE --load-fit $P/onesky_v3/os4_lmc_full/fit"
for r in os4_smacs_full_p3 os4_lmc_full_p3; do
  out=$(~/cadcenv/bin/canfar create headless images.canfar.net/astroai/base:latest -n "${r//_/-}" -c 8 -m 64 -g 1 -e RUN="$r" -e TSKY_SRC=$SRC \
        -e PY=run_library_fit_v14.py -e SPLIT=dither -e FIELD="${FIELD[$r]}" -e "ARGS=${ARGS[$r]}" -- bash $P/scripts/onesky_v3/run_job_v3.sh 2>&1 | tail -1)
  echo "$r: $out"
done
date -u +%FT%TZ
