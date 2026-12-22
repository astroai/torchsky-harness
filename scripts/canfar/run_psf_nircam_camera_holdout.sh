#!/usr/bin/env bash
# Focused improc run. Keep only summaries and provenance outside scratch.
set -euo pipefail
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
archive=${1:?frozen archive path required}
digest=${2:?expected SHA256 required}
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
work=$(mktemp -d /scratch/psf-nircam.XXXXXXXX)
out="${archive%.tar.gz}.results"
mkdir "$out"
exec > >(tee "$out/session.log") 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit-code"' EXIT
echo "$digest  $archive" | sha256sum -c -
cd "$work"
export PIXI_CACHE_DIR="$work/pixi-cache" TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache"
mkdir -p "$TMPDIR" frames results
tar -xzf "$archive"
cat >pixi.toml <<'END_MANIFEST'
[workspace]
name="nircam"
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
from benchmarks.bench_psf_nircam_camera_holdout import locked
locked()'
"${run[@]}" -c 'import json
from benchmarks.stage_psf_m92_native import MANIFEST
for row in json.loads(MANIFEST.read_text())["nominal_dithers"]:
    print("https://mast.stsci.edu/api/v0.1/Download/file?uri="+row["archive_uri"])' > urls
xargs -P3 -n1 bash -c 'curl -fsSL --retry 2 --max-time 420 "$0" -o "frames/${0##*/}"' < urls
"${run[@]}" -m benchmarks.bench_psf_nircam_camera_holdout --input-dir frames --output results/scores.json
cp results/scores.json "$out/"
sha256sum "$out/scores.json"
