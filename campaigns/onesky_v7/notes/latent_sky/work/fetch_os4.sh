#!/bin/zsh
# fetch predictions and side files of the nine os4 fits
C=$1; VCP=~/cadcenv/bin/vcp; A=arc:projects/ots/adass2026
get() { # remote dir, local dir
  mkdir -p $2
  $VCP "$1/*.npz" $2/ >/dev/null 2>&1 || echo "FAIL $1"
  echo "$2: $(ls $2 | wc -l | tr -d ' ') files"
}
for r in os4_smacs_ctrl os4_smacs_state os4_smacs_lat os4_smacs_lat11 os4_smacs_lat_state os4_smacs_full; do
  get $A/protocol/v1/pred/SMACS/$r/dither $C/pred_$r &
  get $A/onesky_v3/$r/xpred $C/xruns/$r/xpred &
  wait
done
for r in os4_lmc_ctrl os4_lmc_lat_state os4_lmc_full; do
  get $A/protocol/v1/pred/LMC/$r/dither $C/lmc/pred_$r &
  get $A/onesky_v3/$r/xpred $C/lmc/xruns/$r/xpred &
  wait
  $VCP $A/onesky_v3/$r/fit.log $C/lmc/$r.fit.log >/dev/null 2>&1
done
for r in os4_smacs_ctrl os4_smacs_state os4_smacs_lat os4_smacs_lat11 os4_smacs_lat_state os4_smacs_full; do
  $VCP $A/onesky_v3/$r/fit.log $C/$r.fit.log >/dev/null 2>&1; $VCP $A/onesky_v3/$r/session.log $C/$r.session.log >/dev/null 2>&1
done
for r in os4_lmc_ctrl os4_lmc_lat_state os4_lmc_full; do $VCP $A/onesky_v3/$r/session.log $C/lmc/$r.session.log >/dev/null 2>&1; done
echo ALLDONE; du -sh $C/xruns/os4_* $C/lmc/xruns 2>/dev/null
