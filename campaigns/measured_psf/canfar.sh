#!/usr/bin/env bash
# Runs in one CANFAR session with a GPU, in the astroai/improc image: ``measure_psf`` on the GPU, Piff and PSFEx on the
# cores of the same machine. See submit.py.
#
#   canfar.sh OUT [ARGS of bench_measured_psf]     writes OUT.json and OUT.log beside this script
#
# The archive beside this script holds torchsky/, benchmarks/ and the exposure.
set -euo pipefail

HERE=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
OUT=$HERE/${1:?a name for the result}
shift
WORK=${SCRATCH:-/scratch}/measured_psf
export PYTHONNOUSERSITE=1 TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip
unset PYTHONPATH
mkdir -p "$TMPDIR" "$WORK/code" "$WORK/bin"
exec > >(tee "$OUT.log") 2>&1
echo "$(nproc) of $(grep -m 1 'model name' /proc/cpuinfo), $(date -u +%FT%TZ)"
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
device=cpu
if command -v nvidia-smi >/dev/null; then
  where=cu130
  device=cuda
  nvidia-smi
fi
install "torch==2.14.0" --index-url "https://download.pytorch.org/whl/$where"
install numpy scipy "torchfits==1.3.3" "piff==1.7.0" "galsim==2.8.5" scikit-build-core nanobind cmake ninja setuptools wheel
cd "$WORK/code"
mv torchsky "$WORK/torchsky" # out of the way of the installed one
PATH=$WORK/venv/bin:$PATH install --no-build-isolation --no-deps "$WORK/torchsky"
extractor=$(command -v source-extractor || command -v sextractor || command -v sex)
echo "ready $(date -u +%FT%TZ)"
"$python" -m benchmarks.bench_measured_psf exposure.fits "$OUT.json" "$WORK/run" \
  --device "$device" --extractor "$extractor" "$@"
echo "done $(date -u +%FT%TZ)"
