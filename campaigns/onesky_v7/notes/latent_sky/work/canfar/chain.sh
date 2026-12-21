#!/bin/bash
# Launch each dependent run once its source fit is saved. One line per launch in chain.out. Ends when all six are launched or after 7 hours.
S=/private/tmp/claude-502/-Users-fabbros-src-astroai-torchsky/6d0d5800-ed99-4132-ac31-f3c3496330ea/scratchpad/canfar
A=/arc/projects/ots/adass2026
T=torchsky-wt-45fc2a44-ed7f0bcf.tar.gz
X="--splits $A/scripts/onesky_v3/splits_SMACS_cross.json"
R="--internal coarse_reg:xcorr --internal coarse_reg_radius:1.5"
L="pca:1,pca:2,pca:3,pca:4,pca:6,ae:1,ae:2,ae:3,ae:4,aeshape:2,aeshape:3,aeshape:4"
launch() { # session-name run score job-script args
  ~/cadcenv/bin/canfar create headless images.canfar.net/astroai/base:latest -n "$1" -c 8 -m 64 -g 1 -e RUN="$2" -e TSKY_SRC="$T" -e PY=run_library_fit_v5.py \
    -e SPLIT=dither -e SCORE="$3" -e "ARGS=$5" -- bash $A/scripts/onesky_v3/$4 2>&1 | tail -1
}
ready() { ~/cadcenv/bin/vls arc:projects/ots/adass2026/onesky_v3/$1/fit/manifest.json >/dev/null 2>&1; }
# name | source run | session | score | script | args
jobs=(
"x_h2j_base|x_hst_base|os3-x-h2j-base|1|run_job_v2.sh|$X --instruments NIRCAM --sky-from $A/onesky_v3/x_hst_base/fit --budget-min 100 $R"
"x_h2j_direct|x_hst_direct|os3-x-h2j-direct|1|run_job_v2.sh|$X --instruments NIRCAM --sky-from $A/onesky_v3/x_hst_direct/fit --budget-min 100 $R --internal direct_compact:1"
"x_j2h_base|lib_base_s0|os3-x-j2h-base|0|run_job_v2.sh|$X --instruments WFC3_IR --sky-from $A/onesky_v3/lib_base_s0/fit --budget-min 100 $R"
"x_j2h_direct|lib_direct_s0|os3-x-j2h-direct|0|run_job_v2.sh|$X --instruments WFC3_IR --sky-from $A/onesky_v3/lib_direct_s0/fit --budget-min 100 $R --internal direct_compact:1"
"lat_base_s0|lib_base_s0|os3-lat-base|1|run_job_v3.sh|--load-fit $A/onesky_v3/lib_base_s0/fit --latents $L"
"lat_direct_s0|lib_direct_s0|os3-lat-direct|1|run_job_v3.sh|--load-fit $A/onesky_v3/lib_direct_s0/fit --latents $L"
)
done_n=0
for i in $(seq 1 84); do
  for k in "${!jobs[@]}"; do
    [ -z "${jobs[$k]}" ] && continue
    IFS='|' read -r run src sess score script args <<< "${jobs[$k]}"
    if ready "$src"; then
      echo "$(date -u +%FT%TZ) $run (from $src): $(launch "$sess" "$run" "$score" "$script" "$args")" >> $S/chain.out
      jobs[$k]=""; done_n=$((done_n+1))
    fi
  done
  [ $done_n -ge 6 ] && break
  sleep 300
done
echo "chain finished: $done_n of 6 launched"; cat $S/chain.out
