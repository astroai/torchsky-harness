#!/usr/bin/env bash
# CANFAR CPU job (no GPU), track A scouting 2 (17 Dec 2026): what a SPHEREx-only fit at the NEP deep field needs.
# Why: scouting 1 (track_a_scout1) found NEP deep the best field for testing learned against frozen spectra on
# SPHEREx alone: 32,236 Level-2 files hold its centre (SMACS: 608; some may be reprocessings of one exposure)
# and zensus 20261019 has 12,905 good galaxy
# spec-z within 1 deg, z 0.1-1.5 (SMACS: four cluster members). JWST does not cover it, so the scene must come
# from a reference catalogue (ROADMAP_AND_HANDOFF.md 5.15).
# What: (1) spherex_field_inventory.py: every L2 image holding the centre (IRSA TAP metadata, saved as CSV),
# the distinct exposures (newest version), counts at 0.5-2 deg offsets, three 10' cutouts (IRSA IBE cutout
# service) checked with the track A loader, then a pilot of 600 10' cutouts of distinct exposures spread over
# detectors and time (refused above 25 GB) into data/nep/spherex_l2_cutout10arcmin with a
# manifest; zensus spec-z inside the cutout. (2) reference_catalog_inventory.py: the HATS catalogues on arc
# with their rows near the centre, the folder names of candidate survey projects, IRSA Euclid / WISE tables
# and the Legacy Surveys sweep files covering the centre (names and sizes only).
# Reads catalogue partitions in place (read only); writes cutouts under data/nep and JSON/CSV/log under
# onesky/v7/track_a_scout2. Scripts: onesky/scripts/v7/track_a_scout2 (stage_s2_learned_scripts.sh).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_scout2
OUT=$ROOT/onesky/v7/track_a_scout2
DATA=$ROOT/data/nep/spherex_l2_cutout10arcmin
ZENSUS=/arc/projects/hats/zensus/20261019/zensus_20261019
RA=270.0
DEC=66.5607
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
[ -d "$ZENSUS/dataset" ] || { echo "missing $ZENSUS/dataset"; exit 1; }
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvScout2
/scratch/venvScout2/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvScout2/bin/pip install -q "numpy>=2.0" scipy polars "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvScout2/bin/python
"$PY" -c "import torch, torchfits, torchsky, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, polars.__version__)"

RC=0
echo "=== spherex inventory $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u spherex_field_inventory.py --name NEP_deep --ra $RA --dec $DEC --offsets 0.5,1,2 \
  --size 10 --check 3 --pilot 600 --max-gb 25 --workers 8 --data-dir "$DATA" --scratch /scratch/job/cutout_check \
  --zensus "$ZENSUS" --out "$OUT/spherex_field_inventory.json") || RC=1
echo "=== reference catalogues $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u reference_catalog_inventory.py --name NEP_deep --ra $RA --dec $DEC --radius 0.1 \
  --hats-roots /arc/projects/hats --list-roots "/arc/projects:1,/arc/projects/unions:2,/arc/projects/euclid:2" \
  --out "$OUT/reference_catalog_inventory.json") || RC=1
du -sh "$DATA" 2>/dev/null
echo "rc=$RC end=$(date -u +%FT%TZ)"
exit $RC
