#!/usr/bin/env bash
set -euo pipefail

work=$(realpath -e -- "${1:?expected an existing /scratch working directory}")
device=${2:?expected cuda or cpu}
case "$work" in
  /scratch/*) ;;
  *) echo 'work must be under /scratch' >&2; exit 2 ;;
esac
case "$device" in
  cuda) torch_package=pytorch-gpu ;;
  cpu) torch_package=pytorch-cpu ;;
  *) echo 'device must be cuda or cpu' >&2; exit 2 ;;
esac

summary="$work/pilot/summary.json"
finish() {
  local rc=$?
  if [[ -n ${DECAM_CHECKPOINT:-} ]]; then
    printf '%s\n' "$rc" > "$DECAM_CHECKPOINT/exit-status" || true
  fi
  if [[ -f $summary ]]; then
    if ! sha256sum "$summary" | sed 's/^/DECAM_SCORE_SHA256 /' ||
       ! gzip -nc "$summary" | base64 -w 1000 | sed 's/^/DECAM_SCORE_BASE64 /'; then
      if [[ $rc == 0 ]]; then rc=1; fi
    fi
  elif [[ $rc == 0 ]]; then
    echo "DECam benchmark did not write $summary" >&2
    rc=1
  fi
  printf 'DECAM_EXIT %d\n' "$rc"
  exit "$rc"
}
trap finish EXIT

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONPATH
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/matplotlib"
export PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
export RATTLER_CACHE_DIR="$PIXI_CACHE_DIR" UV_CACHE_DIR="$work/uv-cache"
export XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/share" XDG_STATE_HOME="$work/state"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME/astropy" "$XDG_CONFIG_HOME/astropy"

bundle="$work/bundle"
manifest="$bundle/campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json"
release_url=https://files.pythonhosted.org/packages/6a/d9/b6d64de54c6a8d27869e1225ce694145977b2ed0bb8f3f23cadd1f6aa06e/torchsky-0.6.0.tar.gz
release_sha=10f6d41c0d6517c19563f94f6f66ec7250151292d1610998da0b1be257e4c43e
cd "$work"
printf 'DECAM_WORK %s\nDECAM_DEVICE %s\n' "$work" "$device"
sha256sum "$manifest" "$bundle/subject-overlay/"*.py
curl -fsSL --retry 2 --max-time 180 "$release_url" -o release.tar.gz
printf '%s  %s\n' "$release_sha" release.tar.gz | sha256sum -c -
tar -xzf release.tar.gz
cp "$bundle/subject-overlay/"*.py torchsky-0.6.0/src/torchsky/map/operators/
tar -czf torchsky.tar.gz torchsky-0.6.0
sha256sum torchsky.tar.gz

cd "$bundle"
cat > pixi.toml <<TOML
[workspace]
name = "psf-decam"
channels = ["conda-forge"]
platforms = ["linux-64"]
[dependencies]
python = "3.13.*"
pip = "*"
setuptools = "*"
wheel = "*"
cmake = "*"
ninja = "*"
cxx-compiler = "*"
scikit-build-core = "*"
nanobind = "*"
$torch_package = ">=2.14"
numpy = ">=2"
scipy = "*"
[pypi-dependencies]
torchfits = "==1.3.3"
galsim = "==2.8.5"
astropy = ">=7"
TOML
if [[ $device == cuda ]]; then
  nvidia-smi
  printf '\n[system-requirements]\ncuda = "13.0"\n' >> pixi.toml
fi
cat > pyproject.toml <<'TOML'
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"
[project]
name = "torchsky-harness"
version = "0.1.0"
TOML

# The AstroAI improc image already provides both required Astromatic binaries.
# Resolve the source extractor under the names used by different distributions.
mkdir "$work/bin"
command -v psfex
extractor=$(command -v source-extractor || command -v sextractor || command -v sex)
ln -s "$extractor" "$work/bin/source-extractor"
ln -s "$extractor" "$work/bin/sextractor"
ln -s "$extractor" "$work/bin/sex"
export PATH="$work/bin:$PATH"

pixi install
run=(pixi run --as-is -- python)
if [[ $device == cuda ]]; then
  "${run[@]}" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda").cpu())'
fi
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$work/torchsky.tar.gz"
"${run[@]}" -m pip install 'piff==1.7.0'
"${run[@]}" -m benchmarks.bench_psf_decam_multiband \
  --manifest "$manifest" --work "$work/pilot" --device "$device"
