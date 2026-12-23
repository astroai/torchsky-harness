#!/usr/bin/env bash
# Prepare the fields, train the rule or test it, in a headless session on CANFAR.
#
#   canfar.sh prepare SET                  take fields that nobody has taken yet, several at a time, until none is left
#   canfar.sh add SET BASE OUT             the same with Hubble's filters in SET, added to the fields prepared for BASE;
#                                          writes OUT/prepared, with links to the fields of BASE that Hubble did not see
#   canfar.sh train SET NAME ARGS...       train.py; writes trained/NAME.pt
#   canfar.sh sure SET NAME PART ARGS...   sure.py collect; writes trained/NAME.rows/PART.pt
#   canfar.sh learn SET NAME               sure.py learn, from all these rows; writes trained/NAME.sure.pt
#   canfar.sh score SET NAME PART ARGS...  score.py, with the stated errors of the last step if they are there; writes
#                                          trained/NAME.scores/PART.json
#   canfar.sh picture SET NAME PART ARGS...  picture.py, in the same way; writes trained/NAME.scores/PART.png
#
# Everything lasting is in $MANY_FIELDS: this script and its code in code/ (see submit.py), SET.json with the fields, and
# what the sessions add: SET/taken (one folder per field), SET/prepared, SET/logs, trained/ and logs/.
set -euo pipefail

JOB=${1:?a job}
SET=${2:?a set of fields}
shift 2
ROOT=${MANY_FIELDS:?the folder of the campaign on /arc}
WORK=${SCRATCH:-/scratch}/many_fields
export PYTHONNOUSERSITE=1 TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip
unset PYTHONPATH
# keep freed memory: else every step gives gigabytes back and gets them anew, page by page
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 MALLOC_TOP_PAD_=268435456
mkdir -p "$TMPDIR" "$WORK/code" "$ROOT"/{trained,logs} "$ROOT/$SET"/{taken,prepared,logs}
exec > >(tee -a "$ROOT/logs/$JOB-${skaha_sessionid:-$HOSTNAME}.log") 2>&1
echo "$0 $JOB on $(nproc) of $(grep -m 1 'model name' /proc/cpuinfo), $(date -u +%FT%TZ)"
tar -xf "${BASH_SOURCE[0]%.sh}.tar" -C "$WORK/code"

for candidate in python3.13 python3.12 python3; do
  if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    base=$candidate
    break
  fi
done
"${base:?needs Python 3.12 or later}" -m venv "$WORK/venv"
python=$WORK/venv/bin/python
install() { "$python" -m pip install -q "$@"; }
where=cpu
if command -v nvidia-smi >/dev/null; then
  where=cu130
  nvidia-smi
fi
install "torch==2.14.0" --index-url "https://download.pytorch.org/whl/$where"
install numpy
cd "$WORK/code"
install "torchfits==1.3.1" scikit-build-core nanobind cmake ninja setuptools wheel
mv torchsky "$WORK/torchsky" # out of the way of the installed one
PATH=$WORK/venv/bin:$PATH install --no-build-isolation --no-deps "$WORK/torchsky"
(cd / && "$python" -c "import torchsky.experimental.record as r; print('torchsky from', r.__file__)")
echo "ready $(date -u +%FT%TZ)"

if [ "$JOB" = add ]; then
  BASE=$ROOT/${1:?the set to add to}/prepared
  OUT=$ROOT/${2:?a name for both}/prepared
  mkdir -p "$OUT"
elif [ "$JOB" != prepare ]; then
  FIELDS=$ROOT/$SET/prepared
  RULE=$ROOT/trained/${1:?a name for the rule}
  shift
  mkdir -p "$RULE.rows" "$RULE.scores"
fi
case $JOB in
  train) exec "$python" train.py "$FIELDS" "$RULE.pt" "$@" ;;
  learn) exec "$python" sure.py learn "$RULE.sure.pt" "$RULE.rows"/*.pt ;;
  sure)
    part=${1:?a name for the rows}
    shift
    exec "$python" sure.py collect "$FIELDS" "$RULE.pt" "$RULE.rows/$part.pt" "$WORK/blur" "$@"
    ;;
  score)
    part=${1:?a name for the scores}
    shift
    [ -e "$RULE.sure.pt" ] && set -- --sure "$RULE.sure.pt" "$@"
    exec "$python" score.py "$FIELDS" "$RULE.pt" "$RULE.scores/$part.json" "$WORK/blur" "$@"
    ;;
  picture)
    part=${1:?a name for the picture}
    shift
    install matplotlib
    [ -e "$RULE.sure.pt" ] && set -- --sure "$RULE.sure.pt" "$@"
    exec "$python" picture.py --targets "$ROOT/nircam.json" "$FIELDS" "$RULE.pt" "$RULE.scores/$part.png" "$WORK/blur" "$@"
    ;;
esac

take() { # print the next field and mark it as taken; fail when none is left
  local name
  for name in $("$python" -c "import json, sys; print(*(f['name'] for f in json.load(open(sys.argv[1]))))" "$ROOT/$SET.json"); do
    if mkdir "$ROOT/$SET/taken/$name" 2>/dev/null; then
      echo "$name"
      return 0
    fi
  done
  return 1
}

work() {
  local name log steps
  while name=$(take); do
    log=$ROOT/$SET/logs/$name.log
    steps=(prepare.py "$ROOT/$SET.json" "$name" "$ROOT/$SET/prepared")
    [ "$JOB" = add ] && steps=(add_hubble.py "$ROOT/$SET.json" "$name" "$BASE" "$OUT")
    if "$python" "${steps[@]}" "$WORK/$name" --threads 4 >"$log" 2>&1; then
      tail -n 1 "$log"
    else
      echo "$name failed: $(tail -n 1 "$log")"
    fi
    rm -rf "${WORK:?}/$name"
  done
}

workers=()
for ((k = 0; k < $(nproc) / 4; k++)); do
  work &
  workers+=($!)
done
wait "${workers[@]}" # a bare wait would wait for tee too, which ends after this script
if [ "$JOB" = add ]; then
  for path in "$BASE"/*; do
    [ -e "$OUT/${path##*/}" ] || ln -s "$path" "$OUT/"
  done
fi
echo "no field left $(date -u +%FT%TZ)"
