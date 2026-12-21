#!/bin/zsh
# Second seed (seed 1) of two 12-hour SMACS fits, launched 25 Nov 2026 by launch_os4_seed1.sh: fetch and score, on the same pixels and
# with the same pipeline error as score_os4.sh.
# Usage: zsh score_os4_seeds.sh <scratch folder that holds canfar/ and summary/>     (canfar/ as filled by fetch_os4.sh)
# Outputs in <scratch>/summary: os4_seeds_jwst.json (paired differences from the first-seed control), os4_seeds_jwst_s1.json (from the
# second-seed control), os4_seeds_hst.json (held-out HST, classes from the first-seed control's prediction).
S=${1:?scratch folder}; C=$S/canfar; OUT=$S/summary
H=/Users/fabbros/src/astroai/torchsky-harness/campaigns/continuous_sky/onesky_v3
PY=/Users/fabbros/src/astroai/torchsky/.pixi/envs/test/bin/python
VCP=~/cadcenv/bin/vcp; A=arc:projects/ots/adass2026
export PYTHONNOUSERSITE=1
for r in os4_smacs_ctrl_s1 os4_smacs_lat_state_s1; do
  mkdir -p $C/pred_$r $C/xruns/$r/xpred
  $VCP "$A/protocol/v1/pred/SMACS/$r/dither/*.npz" $C/pred_$r/ >/dev/null 2>&1 || echo "FAIL pred $r"
  $VCP "$A/onesky_v3/$r/xpred/*.npz" $C/xruns/$r/xpred/ >/dev/null 2>&1 || echo "FAIL xpred $r"
  $VCP $A/onesky_v3/$r/fit.log $C/$r.fit.log >/dev/null 2>&1; $VCP $A/onesky_v3/$r/session.log $C/$r.session.log >/dev/null 2>&1
  echo "$r: $(ls $C/pred_$r | wc -l | tr -d ' ') protocol predictions, $(ls $C/xruns/$r/xpred | wc -l | tr -d ' ') side files"
done
M=(ctrl=$C/pred_os4_smacs_ctrl ctrl_s1=$C/pred_os4_smacs_ctrl_s1 lat_state=$C/pred_os4_smacs_lat_state lat_state_s1=$C/pred_os4_smacs_lat_state_s1)
# 1. the 24 held-out JWST exposures, protocol classes; paired differences from the first-seed control
$PY $H/score_common.py --heldout $C/heldout --kept $C/xpred_lat_base_s0 --reference ctrl --out $OUT/os4_seeds_jwst.json --methods \
  jwst_alone_400=$C/pred_ks_direct_s0_400m $M | head -3
# 2. the same, paired differences from the second-seed control (latents + state against the control, within seed 1)
$PY $H/score_common.py --heldout $C/heldout --kept $C/xpred_lat_base_s0 --reference ctrl_s1 --out $OUT/os4_seeds_jwst_s1.json --methods $M | head -3
# 3. the 15 held-out HST WFC3/IR exposures; classes from the first-seed control's own prediction
$PY $H/score_cross.py --instrument WFC3_IR --reference "ctrl=$C/xruns/os4_smacs_ctrl" --out $OUT/os4_seeds_hst.json --runs \
  "ctrl_s1=$C/xruns/os4_smacs_ctrl_s1" "lat_state=$C/xruns/os4_smacs_lat_state" "lat_state_s1=$C/xruns/os4_smacs_lat_state_s1" \
  "hst_alone_200=$C/xruns/x_hst_direct_ks" | head -3
