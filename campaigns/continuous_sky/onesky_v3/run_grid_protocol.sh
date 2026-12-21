#!/usr/bin/env bash
# CPU job: a grid protocol root for SMACS (make_grid_splits.py), reference mosaics that cover the grid (official_align.py --wcs-from:
# v1's aligned WCS, a cut-out of GRID boxes about box 0 on box 0's pixel lattice), its held-out masks (protocol v1's make_heldout_masks.py)
# and the zero method's scores. Writes only the new folder $G (refuses if it exists); v1's aligned WCS and noise factors are linked or
# copied from v1, never changed. jwst is pinned to the version of v1's alignment (v1/code/pip-freeze-align.txt) when that file names one.
#   canfar create headless images.canfar.net/astroai/base:latest -n torchsky-gridproto -c 8 -m 64 -e GRID=3 -e BASE=<splits file on arc> \
#     -- bash /arc/projects/astroai/torchsky/onesky/scripts/legacy_adass2026/onesky_v3/<code folder>/run_grid_protocol.sh
# env: GRID (odd, default 3), BASE (the base splits, e.g. v1's splits_SMACS_cross.json), WORKERS (default 8), MASKS_PY (default v1's code copy),
#      ALIGN_PY (default: official_align.py next to this script, the harness's protocol/official_align.py)
# The scripts it runs (make_grid_splits.py, official_align.py) are taken from this script's own folder, so a new code version can go in a
# new folder on arc.
set -uo pipefail
T=/arc/projects/astroai/torchsky
S=$(cd "$(dirname "$0")" && pwd)
V1=$T/onesky/archive/protocol/v1
GRID=${GRID:-3}; BASE=${BASE:?BASE required}; FIELD=SMACS
G=$T/onesky/archive/protocol/v1g$GRID
[ -e "$G" ] && { echo "refusing: $G exists"; exit 3; }
mkdir -p "$G/code" "$G/heldout/$FIELD" "$G/logs" "$G/scores"
exec > >(tee -a "$G/logs/grid_protocol.log") 2>&1
echo "start $(date -u +%FT%TZ) host=$(hostname) nproc=$(nproc) grid=$GRID base=$BASE"
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export CRDS_SERVER_URL=https://jwst-crds.stsci.edu CRDS_PATH=$T/calib/crds_cache
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" /scratch/align_work
JWST=$(grep -i '^jwst==' "$V1/code/pip-freeze-align.txt" 2>/dev/null || echo jwst)
echo "jwst requirement: $JWST"
python3 -m venv /scratch/venvM && /scratch/venvM/bin/pip install -q "$JWST" scipy astropy "torchfits>=1.3.3" 2>&1 | grep -v notice
PY=/scratch/venvM/bin/python
$PY -c "import jwst, torchfits" 2>/dev/null || { echo "install with $JWST failed: unpinned jwst"; /scratch/venvM/bin/pip install -q jwst scipy astropy "torchfits>=1.3.3" 2>&1 | grep -v notice; }
/scratch/venvM/bin/pip freeze > "$G/code/pip-freeze.txt"
ALIGN_PY=${ALIGN_PY:-$S/official_align.py}
cp "$S/make_grid_splits.py" "$S/$(basename "$0")" "$ALIGN_PY" "$G/code/"
for f in score.py make_heldout_masks.py; do [ -f "$V1/code/$f" ] && cp "$V1/code/$f" "$G/code/"; done
MASKS_PY=${MASKS_PY:-$G/code/make_heldout_masks.py}
$PY -u "$S/make_grid_splits.py" "$BASE" "$G/splits_$FIELD.json" --grid "$GRID" --workers "${WORKERS:-8}" \
  --remap /arc/projects/ots/torchsky-data/jwst_smacs0723=$T/data/smacs0723/jwst_cal \
  --remap /arc/projects/ots/torchsky-data/hst_smacs0723=$T/data/smacs0723/hst || { echo "grid splits failed"; exit 4; }
cp "$V1/noise_factors_$FIELD.json" "$G/"
ln -s "$V1/align_$FIELD" "$G/align_$FIELD"
SIZE=$($PY -c "import json;print($GRID*[b for b in json.load(open('$G/splits_$FIELD.json'))['boxes'] if str(b['id'])=='0'][0]['size_arcsec'])")
echo "reference mosaics: cut-out $SIZE arcsec about box 0, v1's aligned WCS"
$PY -u "$G/code/$(basename "$ALIGN_PY")" --field "$FIELD" --out "$G" --tag grid --wcs-from "$G/align_$FIELD" --cutout-arcsec "$SIZE" \
  --work /scratch/align_work || { echo "reference mosaics failed"; exit 7; }
sha256sum "$BASE" "$G/splits_$FIELD.json" "$G/code/"* > "$G/code/sha256.txt"
# protocol masks are for NIRCam: HST held-out exposures have none (score_cross.py scores them from the runner's side files)
ONLY=$($PY -c "import json;sp=json.load(open('$G/splits_$FIELD.json'));ex={e['rootname']:e for e in sp['exposures']};print(','.join(sorted({r for s in sp['splits'].values() for r in s['heldout'] if ex[r].get('instrument','NIRCAM')=='NIRCAM'})))")
$PY -u "$MASKS_PY" --field "$FIELD" --root "$G" --stage masks --workers "${WORKERS:-8}" --only "$ONLY" || { echo "masks failed"; exit 5; }
# box 0 against v1: same valid pixels and box ids, and snr_ref equal up to the mosaics' rounding (P8, P9 of official_align.py)
$PY - "$V1/heldout/$FIELD" "$G/heldout/$FIELD" "$G/box0_vs_v1.json" <<'PYEOF'
import glob, json, os, sys
import numpy as np
v1, g, out = sys.argv[1:4]
rows = []
for p in sorted(glob.glob(os.path.join(v1, "*.npz"))):
    q = os.path.join(g, os.path.basename(p))
    if not os.path.exists(q):
        continue
    a, b = np.load(p), np.load(q)
    a0, b0 = a["box_id"] == 0, b["box_id"] == 0
    both = a0 & b0 & np.isfinite(a["snr_ref"]) & np.isfinite(b["snr_ref"])
    d = np.abs(a["snr_ref"][both] - b["snr_ref"][both]) / np.maximum(np.abs(a["snr_ref"][both]), 1.0)
    rows.append(dict(root=os.path.basename(p)[:-4], same_box0=bool((a0 == b0).all()), same_valid=bool((a["valid"][a0] == b["valid"][a0]).all()),
                     n=int(both.sum()), max_rel_snr_diff=float(d.max()) if d.size else None, p99_rel_snr_diff=float(np.percentile(d, 99)) if d.size else None))
summ = dict(n_common=len(rows), all_same_box0=all(r["same_box0"] for r in rows), all_same_valid=all(r["same_valid"] for r in rows),
            max_rel_snr_diff=max((r["max_rel_snr_diff"] or 0.0) for r in rows) if rows else None, exposures=rows)
json.dump(summ, open(out, "w"), indent=1)
print("box 0 against v1:", json.dumps({k: v for k, v in summ.items() if k != "exposures"}), flush=True)
PYEOF
if [ -f "$G/code/score.py" ]; then
  # the zero method (v1's make_zero_pred.py) for every held-out exposure that has a mask
  $PY - "$G" "$FIELD" <<'PYEOF' || exit 6
import json, os, sys
import numpy as np
g, field = sys.argv[1:3]
sp = json.load(open(os.path.join(g, f"splits_{field}.json")))
for s, v in sp["splits"].items():
    d = os.path.join(g, "pred", field, "zero", s)
    os.makedirs(d, exist_ok=True)
    n = 0
    for r in v["heldout"]:
        m = os.path.join(g, "heldout", field, r + ".npz")
        if not os.path.exists(m):
            continue
        shape = np.load(m)["valid"].shape
        np.savez_compressed(os.path.join(d, r + ".npz"), model=np.zeros(shape, np.float32), model_valid=np.ones(shape, bool),
                            meta=json.dumps(dict(method="zero", fitted_on_heldout="nothing")))
        n += 1
    print(f"{field}/zero/{s}: {n} predictions of {len(v['heldout'])} held-out exposures", flush=True)
PYEOF
  for SPL in $($PY -c "import json;print(' '.join(json.load(open('$G/splits_$FIELD.json'))['splits']))"); do
    $PY -u "$G/code/score.py" score --field "$FIELD" --method zero --split "$SPL" --root "$G"
  done
fi
echo "done $(date -u +%FT%TZ)"
