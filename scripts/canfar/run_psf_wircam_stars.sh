#!/usr/bin/env bash
# Focused improc run. Keep only summaries and provenance outside scratch.
set -euo pipefail
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
archive=${1:?frozen archive path required}
digest=${2:?expected SHA256 required}
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
work=$(mktemp -d /scratch/psf-wircam.XXXXXXXX)
out="${archive%.tar.gz}.results"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit-code"' EXIT
echo "$digest  $archive" | sha256sum -c -
cd "$work"
export PIXI_CACHE_DIR="$work/pixi-cache" TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache"
mkdir -p "$TMPDIR" frames results
tar -xzf "$archive"
command -v nebuliser
sha256sum "$(command -v nebuliser)"
cat >pixi.toml <<'END_MANIFEST'
[workspace]
name="wircam"
channels=["conda-forge"]
platforms=["linux-64"]
END_MANIFEST
pix=(pixi run --manifest-path "$work/pixi.toml" --)
improc=/opt/astroai/venv/improc/bin/python
"${pix[@]}" "$improc" -m venv "$work/local"
run=("${pix[@]}" "$work/local/bin/python")
# Inherit the image's installed numerical dependencies behind the local
# site-packages directory. The explicit Torchsky wheel has priority.
site=$("${pix[@]}" "$improc" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
local_site=$("${run[@]}" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
echo "$site" > "$local_site/improc.pth"
cp -r src/torchsky_harness ./torchsky_harness
"${run[@]}" scripts/install_subject.py ./*.whl
"${run[@]}" -c 'import sys,torch,torchsky,torchfits,scipy,numpy;from pathlib import Path
assert Path(torchsky.__file__).is_relative_to(sys.prefix)
print(torchsky.__file__,torch.__version__,numpy.__version__,scipy.__version__)
from torchsky.map.operators.background import split_background_gain'
"${run[@]}" -c 'from benchmarks.stage_psf_wircam_bulge import _manifest_pairs
for row in _manifest_pairs():
 for x in row["products"].values():print(x["url"])' > urls
xargs -P4 -n1 bash -c 'curl -fsSL --retry 4 --max-time 150 "$0" -o "frames/${0##*/}"' < urls
"${run[@]}" -m benchmarks.stage_psf_wircam_bulge --root frames
if [[ ${3:-stars} == reverse ]]; then
    "${run[@]}" -m benchmarks.bench_psf_wircam_selfcal --reverse --casu --workers 4 --root frames --out results/reverse.json
    cp results/reverse.json "$out/"
    sha256sum "$out/reverse.json"
    exit 0
fi
pids=()
for i in 1 2 3 4; do
    "${run[@]}" -m benchmarks.bench_psf_wircam_stars --root frames --chip "$i" --output results &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" != 0 ]]; then exit 1; fi
"${run[@]}" -m benchmarks.bench_psf_wircam_stars --output results
cp results/stars.json "$out/"
sha256sum "$out/stars.json"
