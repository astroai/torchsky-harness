#!/usr/bin/env bash
# Scores of a multi-box grid fit, on CANFAR (CPU, a few minutes): box 0 paired with one-box fits on the pixels they all saw, then every box
# of the grid fit on its own. Reads prediction folders and masks; writes only the new folder $OUT. The script is copied to /scratch first.
# Launch (no GPU):
#   canfar create headless images.canfar.net/astroai/base:latest -n torchsky-grid-score -c 2 -m 16 -e OUT=... -e SCRIPTS=... -e MASKS=... \
#     -e RUN=<grid run folder> -e GRID=<its predictions> -e "ONEBOX=label:PRED label:PRED" -- bash <arc copy of this file>
# env (the launcher drops a value that contains "=": write label:path):
#   OUT      new output folder
#   SCRIPTS  folder on arc with score_common.py from the harness
#   MASKS    held-out masks of the grid protocol (protocol/v1g3/heldout/SMACS)
#   RUN      run folder of the grid fit: RUN/xpred holds what the loader kept, <root>.npz for box 0 and <root>__b<id>.npz for the others
#   GRID     protocol predictions of the grid fit (pred/SMACS/<method>/dither)
#   ONEBOX   "label:PRED ..." protocol predictions of one-box fits; the first is the reference of the paired differences
#   ZERO     optional: predictions of the zero method, listed beside the grid fit over all boxes
set -uo pipefail
OUT=${OUT:?}; RUN=${RUN:?}; GRID=${GRID:?}; MASKS=${MASKS:?}; ONEBOX=${ONEBOX:?}
[ -e "$OUT" ] && { echo "refusing: $OUT exists"; exit 3; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/score.log") 2>&1
echo "start $(date -u +%FT%TZ) host=$(hostname)"
mkdir -p /scratch/score && cp "${SCRIPTS:?}/score_common.py" /scratch/score/ && cp "$SCRIPTS/score_common.py" "$0" "$OUT/" || exit 3
printf '%s\n' "SCRIPTS=$SCRIPTS" "MASKS=$MASKS" "RUN=$RUN" "GRID=$GRID" "ONEBOX=$ONEBOX" "ZERO=${ZERO:-}" > "$OUT/launch.env"
python3 -m venv /scratch/venvS && /scratch/venvS/bin/pip install -q "numpy>=2.0" || exit 4
PY=/scratch/venvS/bin/python
ONE=(); for t in $ONEBOX; do ONE+=("${t/:/=}"); done
rc=0
echo "== box 0, paired with ${ONE[*]%%=*}"
$PY -u /scratch/score/score_common.py --heldout "$MASKS" --kept "$RUN/xpred" --methods "${ONE[@]}" "grid=$GRID" --reference "${ONE[0]%%=*}" \
  --boxes 0 --out "$OUT/box0_paired.json" | tee "$OUT/box0_paired.md" || rc=5
echo "== every box"
$PY -u /scratch/score/score_common.py --heldout "$MASKS" --kept "$RUN/xpred" --methods "grid=$GRID" ${ZERO:+"zero=$ZERO"} --reference grid \
  --boxes all --out "$OUT/all_boxes.json" | tee "$OUT/all_boxes.md" || rc=6
echo "exit=$rc done $(date -u +%FT%TZ)"
exit $rc
