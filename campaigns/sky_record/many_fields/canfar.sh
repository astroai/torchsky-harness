#!/usr/bin/env bash
# Prepare the fields, or train the rule and test it, in a headless session on CANFAR.
#
#   canfar.sh prepare SET              take fields that nobody has taken yet, four at a time, until none is left
#   canfar.sh train SET NAME ARGS...   python train.py FIELDS trained/NAME.pt ARGS..., then the scores on the test fields
#
# Everything lasting is in $MANY_FIELDS: this script and its code in code/ (see submit.py), SET.json with the fields, and
# what the sessions add: SET/taken (one folder per field), SET/prepared, SET/logs, trained/ and logs/.
set -euo pipefail

JOB=${1:?prepare or train}
SET=${2:?a set of fields}
shift 2
ROOT=${MANY_FIELDS:?the folder of the campaign on /arc}
WORK=${SCRATCH:-/scratch}/many_fields
export PYTHONNOUSERSITE=1 TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip
unset PYTHONPATH
mkdir -p "$TMPDIR" "$WORK/code" "$ROOT"/{trained,logs} "$ROOT/$SET"/{taken,prepared,logs}
exec > >(tee -a "$ROOT/logs/$JOB-${skaha_sessionid:-$HOSTNAME}.log") 2>&1
echo "$0 $JOB on $(nproc) processors, $(date -u +%FT%TZ)"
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
[ "$JOB" = train ] && where=cu130
install "torch==2.14.0" --index-url "https://download.pytorch.org/whl/$where"
install numpy
cd "$WORK/code"
install "torchfits==1.3.1" scikit-build-core nanobind cmake ninja setuptools wheel
mv torchsky "$WORK/torchsky" # out of the way of the installed one
PATH=$WORK/venv/bin:$PATH install --no-build-isolation --no-deps "$WORK/torchsky"
(cd / && "$python" -c "import torchsky.experimental.record as r; print('torchsky from', r.__file__)")
echo "ready $(date -u +%FT%TZ)"

if [ "$JOB" = train ]; then
  nvidia-smi
  name=${1:?a name for the rule}
  shift
  "$python" train.py "$ROOT/$SET/prepared" "$ROOT/trained/$name.pt" "$@"
  exec "$python" score.py "$ROOT/$SET/prepared" "$ROOT/trained/$name.pt" "$ROOT/trained/$name.json" "$WORK/blur"
fi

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
  local name log
  while name=$(take); do
    log=$ROOT/$SET/logs/$name.log
    if "$python" prepare.py "$ROOT/$SET.json" "$name" "$ROOT/$SET/prepared" "$WORK/$name" --threads 4 >"$log" 2>&1; then
      tail -n 1 "$log"
    else
      echo "$name failed: $(tail -n 1 "$log")"
    fi
    rm -rf "${WORK:?}/$name"
  done
}

for _ in 1 2 3 4; do work & done
wait
echo "no field left $(date -u +%FT%TZ)"
