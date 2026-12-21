#!/usr/bin/env bash
# The diversity gate of one round of fits, on CANFAR (CPU): paired JWST scores (score_common.py), paired HST scores (score_cross.py), the
# gate (gate.py) and, optionally, the per-source diagnostic (diag_sources.py). Reads run folders and the protocol; writes only $OUT.
# The scripts are copied to /scratch first: files on /arc that a running job reads are never overwritten.
# Launch (no GPU):
#   canfar create headless images.canfar.net/astroai/base:latest -n os3-gate -c 4 -m 32 -e OUT=... -e SCRIPTS=... -e MASKS=... \
#     -e KEPT=... -e "JWST=alone:PRED joint:PRED" -e "HST=alone:RUN joint:RUN" -e "LOGS=jwst:RUN hst:RUN joint:RUN" \
#     -- bash /arc/projects/astroai/torchsky/onesky/scripts/legacy_adass2026/onesky_v3/run_gate_job_v1.sh
# env (the launcher drops a value that contains "=": write label:path, the script turns it into label=path):
#   OUT      new output folder, e.g. /arc/projects/astroai/torchsky/onesky/archive/onesky_v3/gate_6907bc9
#   SCRIPTS  folder on arc with score_common.py, score_cross.py, gate.py and diag_sources.py from the harness (one round's copies)
#   MASKS    the protocol's held-out masks of the JWST split (MASKS/<rootname>.npz: valid, sigma, snr_ref)
#   KEPT     the xpred folder of any JWST library run of the split (pixels the loader kept)
#   JWST     "label:PREDDIR ..." protocol prediction folders of the runs that predict JWST; the first is the reference (JWST alone)
#   HST      "label:RUNDIR ..." run folders whose xpred side files predict HST; the first is the reference (HST alone)
#   LOGS     "label:RUNDIR ..." run folders whose fit.log gives patches and steps: label jwst and hst for the alone fits, and the joint
#            runs' labels as in JWST and HST
#   DIAG     optional "label:RUNDIR ..." for diag_sources.py (the first is the reference), with CAL (folder of the cal files, for the WCS),
#            GAIA and EPOCHS (CSV files, optional) and TSKY_SRC (torchsky tarball in scripts/legacy_adass2026/onesky_v3/; diag_sources.py reads the WCS
#            with torchsky and torchfits)
set -uo pipefail
A=/arc/projects/astroai/torchsky/onesky  # moved from /arc/projects/ots/adass2026 on 28 Nov (migrate_arc_to_astroai.sh)
OUT=${OUT:?}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/gate.log") 2>&1
echo "start $(date -u +%FT%TZ) host=$(hostname)"
eq() { local t out=(); for t in $1; do out+=("${t/:/=}"); done; echo "${out[@]}"; }
first() { local t; for t in $1; do echo "${t%%:*}"; return; done; }
mkdir -p /scratch/gate && cp "${SCRIPTS:?}"/{score_common.py,score_cross.py,gate.py} /scratch/gate/ || exit 3
printf '%s\n' "SCRIPTS=$SCRIPTS" "MASKS=${MASKS:-}" "KEPT=${KEPT:-}" "JWST=${JWST:-}" "HST=${HST:-}" "LOGS=${LOGS:-}" "DIAG=${DIAG:-}" \
  "CAL=${CAL:-}" "GAIA=${GAIA:-}" "EPOCHS=${EPOCHS:-}" "TSKY_SRC=${TSKY_SRC:-}" > "$OUT/launch.env"
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvS && /scratch/venvS/bin/pip install -q "numpy>=2.0" || exit 4
PY=/scratch/venvS/bin/python
rc=0
SC=()
if [ -n "${JWST:-}" ]; then
  # shellcheck disable=SC2046
  $PY -u /scratch/gate/score_common.py --heldout "${MASKS:?}" --kept "${KEPT:?}" --methods $(eq "$JWST") --reference "$(first "$JWST")" \
    --out "$OUT/gate_jwst.json" | tee "$OUT/gate_jwst.md" || rc=5
  SC+=(--score "jwst=$OUT/gate_jwst.json")
fi
if [ -n "${HST:-}" ]; then
  ref=$(eq "$HST" | cut -d' ' -f1); runs=$(eq "$HST" | cut -s -d' ' -f2-)
  # shellcheck disable=SC2086
  $PY -u /scratch/gate/score_cross.py --reference "$ref" --runs $runs --instrument WFC3_IR --out "$OUT/gate_hst.json" \
    | tee "$OUT/gate_hst.md" || rc=6
  SC+=(--score "hst=$OUT/gate_hst.json")
fi
LG=()
for t in ${LOGS:-}; do LG+=(--log "${t%%:*}=${t#*:}/fit.log"); done
if [ ${#SC[@]} -gt 0 ]; then
  $PY -u /scratch/gate/gate.py "${SC[@]}" "${LG[@]}" --out "$OUT/gate.json" | tee "$OUT/gate.md" || rc=7
fi
if [ -n "${DIAG:-}" ]; then
  D=$A/scripts/legacy_adass2026/onesky_v3
  cp "${SCRIPTS}/diag_sources.py" /scratch/gate/ || exit 3
  /scratch/venvS/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu || exit 4
  /scratch/venvS/bin/pip install -q scikit-build-core nanobind cmake ninja "torchfits>=1.3.3" || exit 4
  mkdir -p /scratch/torchsky-src /scratch/wheels && tar -xzf "$D/${TSKY_SRC:?}" -C /scratch/torchsky-src
  /scratch/venvS/bin/pip wheel -q --no-build-isolation --no-deps -w /scratch/wheels /scratch/torchsky-src || exit 4
  /scratch/venvS/bin/pip install -q --no-deps /scratch/wheels/torchsky-*.whl || exit 4
  ref=$(eq "$DIAG" | cut -d' ' -f1); runs=$(eq "$DIAG" | cut -s -d' ' -f2-)
  # shellcheck disable=SC2086
  $PY -u /scratch/gate/diag_sources.py --reference "$ref" --runs $runs ${CAL:+--cal-dir "$CAL"} ${GAIA:+--gaia "$GAIA"} \
    ${EPOCHS:+--epochs "$EPOCHS"} --out "$OUT/diag_sources" | tee "$OUT/diag_sources.md" || rc=8
fi
echo "exit=$rc done $(date -u +%FT%TZ)"
exit $rc
