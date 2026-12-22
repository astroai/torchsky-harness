#!/usr/bin/env bash
# run_job_v6.sh = run_job_v5.sh with checkpoints (22 Dec 2026, after a CANFAR outage killed seven fits at 20-30% of their budget).
# The fit saves its state to $OUT/checkpoint/fit.pt (torchsky's fit_sky(checkpoint=), every 30 min and at the end of the main fit), and
# RESUME=1 relaunches a run whose folder exists: same RUN and env, the fit resumes from that file (registration skipped), the logs are
# appended, and this launch's provenance goes to $OUT/provenance_resume_<UTC time>. Without RESUME=1 an existing $OUT is refused, as before.
# Needs a torchsky tarball with checkpoints (sfabbro/torchsky PR 16 or later). CKPT=0 runs without a checkpoint, and so do
# comparator scripts and runs with --load-fit or --sky-from.
# Everything else is v5's:
# run_job_v5.sh = run_job_v4.sh with the protocol root as a choice (env PR, default protocol v1), for the grid protocols written by
# make_grid_splits.py (protocol/v1g3: box 0 and its eight neighbours). Everything else is v4's.
# run_job_v2.sh moved to the canonical root /arc/projects/astroai/torchsky (the 28 Nov 2026 migration out of /arc/projects/ots/adass2026).
# A one-sky job on real exposures: the torchsky library path (run_library_fit.py) or a comparator (PY=<script>), with provenance,
# protocol-v1 predictions and scoring. Scripts are COPIED to /scratch first; files on /arc that a running job uses are never overwritten
# (upload a new version under a new name instead).
# The split files still name the pre-migration data paths: they are copied to /scratch/splits with the old prefixes swapped for the new
# ones, and the fit always reads its splits from there. env: RUN, TSKY_SRC (tarball in $D, project root at the top), ARGS (runner flags;
# "--splits NAME" with a bare NAME means $D/NAME, rewritten), FIELD (default SMACS), SPLIT (default dither), PY, SCORE (default 1).
# Scoring runs against a /scratch protocol root (rewritten splits, heldout and pred linked from $PR) so that the shared
# scores/<FIELD>/comparison_* files on /arc are not overwritten; the new score goes to $PR/scores/<FIELD>/<METHOD>/ and to $OUT.
# NOTE: the launcher drops an env value that contains "=", so ARGS must not hold one (write --internal key:value).
#   canfar create headless images.canfar.net/astroai/base:latest -n <name> -c 8 -m 64 -g 1 -e RUN=<run> -e TSKY_SRC=torchsky-wt-<id>.tar.gz \
#     -e PY=run_library_fit_v17.py -e "ARGS=--budget-min 400" [-e RESUME=1] -- bash /arc/projects/astroai/torchsky/onesky/scripts/legacy_adass2026/onesky_v3/run_job_v6.sh
set -uo pipefail
T=/arc/projects/astroai/torchsky
D=$T/onesky/scripts/legacy_adass2026/onesky_v3
PR=${PR:-$T/onesky/archive/protocol/v1}
SVO=$T/calib/svo_cache
RUN=${RUN:?}; FIELD=${FIELD:-SMACS}; SPLIT=${SPLIT:-dither}; METHOD=${METHOD:-$RUN}; PY=${PY:?}
OUT=$T/onesky/archive/onesky_v3/$RUN
CK=$OUT/checkpoint/fit.pt
if [ -e "$OUT" ]; then
  [ "${RESUME:-0}" = 1 ] || { echo "refusing: $OUT exists (RESUME=1 resumes it from $CK)"; exit 3; }
  [ -f "$CK" ] || { echo "refusing: RESUME=1 but $CK does not exist"; exit 3; }
  P=$OUT/provenance_resume_$(date -u +%Y%m%dT%H%M%SZ)
else
  [ "${RESUME:-0}" = 1 ] && { echo "refusing: RESUME=1 but $OUT does not exist"; exit 3; }
  P=$OUT/provenance
fi
mkdir -p "$P" "$OUT/checkpoint"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "start $(date -u +%FT%TZ) host=$(hostname) run=$RUN field=$FIELD split=$SPLIT method=$METHOD protocol=$PR resume=${RESUME:-0}"; nvidia-smi -L || true
mkdir -p /scratch/job /scratch/splits && cp "$D/$PY" /scratch/job/job.py && cp "$D/$PY" "$0" "$P/"
remap() {  # old split file -> /scratch/splits/<name> with the data prefixes of the migration
  sed -e 's#/arc/projects/ots/torchsky-data/jwst_smacs0723#/arc/projects/astroai/torchsky/data/smacs0723/jwst_cal#g' \
      -e 's#/arc/projects/ots/torchsky-data/hst_smacs0723#/arc/projects/astroai/torchsky/data/smacs0723/hst#g' \
      -e 's#/arc/projects/ots/adass2026/scripts#/arc/projects/astroai/torchsky/onesky/scripts/legacy_adass2026#g' "$1" > "/scratch/splits/$(basename "$1")"
}
remap "$PR/splits_${FIELD}.json"
FARGS=${ARGS:-}
if [[ " $FARGS " =~ \ --splits\ ([^ ]+) ]]; then
  S=${BASH_REMATCH[1]}; [[ "$S" == */* ]] || S=$D/$S
  remap "$S"; FARGS=${FARGS/--splits ${BASH_REMATCH[1]}/--splits /scratch/splits/$(basename "$S")}
else
  FARGS="$FARGS --splits /scratch/splits/splits_${FIELD}.json"
fi
CKPT=${CKPT:-1}
case "$PY" in run_library_fit*) ;; *) CKPT=0;; esac  # a comparator script has no --checkpoint
[[ " $FARGS " =~ \ --(load-fit|sky-from)[\ =] ]] && CKPT=0  # nothing to checkpoint: no main fit, or a response-only one
if [ "$CKPT" = 1 ]; then FARGS="$FARGS --checkpoint $CK"; elif [ "${RESUME:-0}" = 1 ]; then echo "refusing: RESUME=1 without a checkpoint"; exit 3; fi
if grep -q '/arc/projects/ots/' /scratch/splits/*.json; then echo "unmapped /arc/projects/ots path in splits:"; grep -o '"/arc/projects/ots/[^"]*"' /scratch/splits/*.json | head; exit 5; fi
cp /scratch/splits/*.json "$P/"
printf '%s\n' "TSKY_SRC=${TSKY_SRC}" "ARGS=${ARGS:-}" "FIT_ARGS=$FARGS" "FIELD=$FIELD" "SPLIT=$SPLIT" "METHOD=$METHOD" "PY=$PY" "PR=$PR" "RESUME=${RESUME:-0}" "CKPT=$CKPT" > "$P/launch.env"
sha256sum "$D/${TSKY_SRC}" "$D/$PY" "$PR/code/score.py" "$PR/splits_${FIELD}.json" /scratch/splits/*.json > "$P/sha256.txt"
nvidia-smi > "$P/nvidia-smi.txt" 2>&1 || true
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvC
/scratch/venvC/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvC/bin/pip install -q scikit-build-core nanobind numpy cmake ninja
mkdir -p /scratch/torchsky-src /scratch/wheels && tar -xzf "$D/${TSKY_SRC}" -C /scratch/torchsky-src
/scratch/venvC/bin/pip wheel -q --no-build-isolation --no-deps -w /scratch/wheels /scratch/torchsky-src || exit 4
echo "wheel built $(ls /scratch/wheels) $(date -u +%FT%TZ)"
python3 -m venv /scratch/venvG
/scratch/venvG/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvG/bin/pip install -q "numpy>=2.0" scipy astropy "torchfits>=1.3.3"
/scratch/venvG/bin/pip install -q --no-deps /scratch/wheels/torchsky-*.whl
/scratch/venvG/bin/pip freeze > "$P/pip-freeze.txt"
/scratch/venvG/bin/python -c "import torch, torchfits, torchsky; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'torchfits', torchfits.__version__, 'torchsky', torchsky.__version__)" | tee "$P/versions.txt"
echo "fit start $(date -u +%FT%TZ)"
# shellcheck disable=SC2086
(cd /scratch && /scratch/venvG/bin/python -u /scratch/job/job.py --field "$FIELD" --split "$SPLIT" --method-name "$METHOD" --out "$OUT" \
   --protocol-root "$PR" --svo-cache "$SVO" $FARGS)
rc=$?
echo "fit exit=$rc $(date -u +%FT%TZ)"
if [ "$rc" = 0 ] && [ "${SCORE:-1}" = 1 ]; then
  SR=/scratch/proot; mkdir -p "$SR/scores"; ln -s "$PR/heldout" "$SR/heldout"; ln -s "$PR/pred" "$SR/pred"; cp "/scratch/splits/splits_${FIELD}.json" "$SR/"
  /scratch/venvG/bin/python -u "$PR/code/score.py" score --root "$SR" --field "$FIELD" --method "$METHOD" --split "$SPLIT" 2>&1 | tee "$OUT/score.txt"
  if [ -f "$SR/scores/$FIELD/$METHOD/$SPLIT.json" ]; then
    cp "$SR/scores/$FIELD/$METHOD/$SPLIT.json" "$OUT/score_${SPLIT}.json"
    [ -e "$PR/scores/$FIELD/$METHOD" ] || { mkdir -p "$PR/scores/$FIELD/$METHOD" && cp "$SR/scores/$FIELD/$METHOD/$SPLIT.json" "$PR/scores/$FIELD/$METHOD/"; }
  fi
fi
echo "done rc=$rc $(date -u +%FT%TZ)"
exit $rc
