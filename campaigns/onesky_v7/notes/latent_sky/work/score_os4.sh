#!/bin/zsh
# Scores of the nine 12-hour fits of 24 Nov 2026 (os4_*), every table on identical pixels, with the pipeline error.
# Usage: zsh score_os4.sh <scratch folder that holds canfar/ and summary/>
# Inputs fetched by fetch_os4.sh: canfar/pred_<run>, canfar/xruns/<run>/xpred, canfar/lmc/pred_<run>.
S=${1:?scratch folder}; C=$S/canfar; OUT=$S/summary
H=/Users/fabbros/src/astroai/torchsky-harness/campaigns/continuous_sky/onesky_v3
PY=/Users/fabbros/src/astroai/torchsky/.pixi/envs/test/bin/python
export PYTHONNOUSERSITE=1
SM=(ctrl state lat lat11 lat_state full full_first)
# `full` is the fit weighted by the model's noise, predicted again on 25 Nov from the saved fit with the held-out stripes weighted by the
# model's noise (run os4_*_full_p3, torchsky c686d2bc: the model's noise and the fit's Huber loss); `full_first` is its first prediction, kept to document the fault.
dir() { case $1 in full) echo os4_smacs_full_p3;; full_first) echo os4_smacs_full;; *) echo os4_smacs_$1;; esac }
# 1. SMACS, the 24 held-out JWST exposures, protocol classes (official mosaic's signal-to-noise). Paired differences from the control.
$PY $H/score_common.py --heldout $C/heldout --kept $C/xpred_lat_base_s0 --reference ctrl --out $OUT/os4_smacs_jwst.json --methods \
  pipeline=$C/pred_stage3_blot jwst_alone_200=$C/pred_ks_direct_s0 jwst_alone_400=$C/pred_ks_direct_s0_400m joint_200=$C/pred_x_joint_direct_ks2 \
  $(for m in $SM; do echo $m=$C/pred_$(dir $m); done) | head -3
# 2. the same, paired differences from JWST alone at 400 minutes (the gate "no worse than alone")
$PY $H/score_common.py --heldout $C/heldout --kept $C/xpred_lat_base_s0 --reference jwst_alone_400 --out $OUT/os4_smacs_jwst_vs_alone.json --methods \
  jwst_alone_400=$C/pred_ks_direct_s0_400m joint_200=$C/pred_x_joint_direct_ks2 $(for m in $SM; do echo $m=$C/pred_$(dir $m); done) | head -3
# 3. SMACS, the 15 held-out HST WFC3/IR exposures (no protocol mask): classes from the reference's own prediction.
$PY $H/score_cross.py --instrument WFC3_IR --reference "ctrl=$C/xruns/os4_smacs_ctrl" --out $OUT/os4_smacs_hst.json --runs \
  "hst_alone_200=$C/xruns/x_hst_direct_ks" "joint_200=$C/xruns/x_joint_direct_ks2" $(for m in ${SM:1}; do echo $m=$C/xruns/$(dir $m); done) | head -3
$PY $H/score_cross.py --instrument WFC3_IR --reference "hst_alone_200=$C/xruns/x_hst_direct_ks" --out $OUT/os4_smacs_hst_vs_alone.json --runs \
  "joint_200=$C/xruns/x_joint_direct_ks2" $(for m in $SM; do echo $m=$C/xruns/$(dir $m); done) | head -3
# 4. LMC, the 20 held-out exposures. Paired differences from the control.
$PY $H/score_common.py --heldout $C/lmc/heldout --kept $C/lmc/xpred_lmc4_ks_direct_s0 --reference ctrl --out $OUT/os4_lmc.json --methods \
  pipeline=$C/lmc/pred_stage3_blot ctrl_200=$C/lmc/pred_lmc5_ks_direct_s0 ctrl=$C/lmc/pred_os4_lmc_ctrl lat_state=$C/lmc/pred_os4_lmc_lat_state \
  full=$C/lmc/pred_os4_lmc_full_p3 full_first=$C/lmc/pred_os4_lmc_full | head -3
