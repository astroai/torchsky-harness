#!/usr/bin/env bash
# CPU job: a grid protocol root for SMACS (make_grid_splits.py), its held-out masks (protocol v1's make_heldout_masks.py) and the zero
# method's scores. Writes only the new folder $G (refuses if it exists); v1's aligned WCS, reference mosaics and noise factors are linked or
# copied from v1, never changed.
#   canfar create headless images.canfar.net/astroai/base:latest -n torchsky-gridproto -c 8 -m 64 -e GRID=3 -e BASE=<splits file on arc> \
#     -- bash /arc/projects/astroai/torchsky/onesky/scripts/legacy_adass2026/onesky_v3/run_grid_protocol.sh
# env: GRID (odd, default 3), BASE (the base splits, e.g. v1's splits_SMACS_cross.json), WORKERS (default 8), MASKS_PY (default v1's code copy)
set -uo pipefail
T=/arc/projects/astroai/torchsky
D=$T/onesky/scripts/legacy_adass2026/onesky_v3
V1=$T/onesky/archive/protocol/v1
GRID=${GRID:-3}; BASE=${BASE:?BASE required}; FIELD=SMACS
G=$T/onesky/archive/protocol/v1g$GRID
[ -e "$G" ] && { echo "refusing: $G exists"; exit 3; }
mkdir -p "$G/code" "$G/heldout/$FIELD" "$G/logs" "$G/scores"
exec > >(tee -a "$G/logs/grid_protocol.log") 2>&1
echo "start $(date -u +%FT%TZ) host=$(hostname) nproc=$(nproc) grid=$GRID base=$BASE"
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvM && /scratch/venvM/bin/pip install -q jwst scipy astropy "torchfits>=1.3.3" 2>&1 | grep -v notice
/scratch/venvM/bin/pip freeze > "$G/code/pip-freeze.txt"
PY=/scratch/venvM/bin/python
cp "$D/make_grid_splits.py" "$D/run_grid_protocol.sh" "$G/code/"
for f in score.py make_heldout_masks.py make_zero_pred.py; do [ -f "$V1/code/$f" ] && cp "$V1/code/$f" "$G/code/"; done
MASKS_PY=${MASKS_PY:-$G/code/make_heldout_masks.py}
$PY -u "$D/make_grid_splits.py" "$BASE" "$G/splits_$FIELD.json" --grid "$GRID" --workers "${WORKERS:-8}" \
  --remap /arc/projects/ots/torchsky-data/jwst_smacs0723=$T/data/smacs0723/jwst_cal \
  --remap /arc/projects/ots/torchsky-data/hst_smacs0723=$T/data/smacs0723/hst || { echo "grid splits failed"; exit 4; }
cp "$V1/noise_factors_$FIELD.json" "$G/"
ln -s "$V1/align_$FIELD" "$G/align_$FIELD"
for f in "$V1"/ref_${FIELD}_*_i2d.fits; do ln -s "$f" "$G/"; done
sha256sum "$BASE" "$G/splits_$FIELD.json" "$G/code/"* > "$G/code/sha256.txt"
$PY -u "$MASKS_PY" --field "$FIELD" --root "$G" --stage masks --workers "${WORKERS:-8}" || { echo "masks failed"; exit 5; }
if [ -f "$G/code/make_zero_pred.py" ]; then
  $PY -u "$G/code/make_zero_pred.py" --field "$FIELD" --root "$G" || exit 6
  for S in $($PY -c "import json;print(' '.join(json.load(open('$G/splits_$FIELD.json'))['splits']))"); do
    $PY -u "$G/code/score.py" score --field "$FIELD" --method zero --split "$S" --root "$G"
  done
fi
echo "done $(date -u +%FT%TZ)"
