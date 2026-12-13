#!/usr/bin/env bash
set -euo pipefail

archive=${1:?expected path to frozen MegaCam inputs}
source_file=${2:?expected path to the MCCD benchmark source}
work=${3:?expected /scratch working directory}
marker=MCCD
device=cpu
case "${4:-}" in
  --mosaic-accuracy) marker=MOSAIC ;;
  --mosaic-ablation) marker=MOSAIC_ABLATION ;;
esac
if [[ $marker != MCCD ]]; then
  if [[ ${5:-} == --cuda ]]; then
    device=cuda
  fi
fi
case "$work/" in
  /scratch/*) ;;
  *) echo "work must be under /scratch" >&2; exit 2 ;;
esac
mkdir -p "$work"
cd "$work"
trap 'rc=$?; printf "%s_EXIT %d\n" "$marker" "$rc"' EXIT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONWARNINGS="ignore:Keyword name"
unset PYTHONPATH
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/matplotlib"
export PIP_CACHE_DIR="$work/pip-cache" PIXI_CACHE_DIR="$work/pixi-cache"
export XDG_CACHE_HOME="$work/cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$work/input"
sha256sum "$source_file"
if [[ $archive == public ]]; then
  bundle=$(dirname "$(dirname "$source_file")")
  mkdir "$work/harness"
  cp -R "$bundle/benchmarks" "$bundle/src" "$bundle/scripts" "$work/harness/"
  cd "$work/input"
  if [[ $marker != MOSAIC_ABLATION ]]; then
    vcp 'vos:cfis/pitcairn/2784453p.fits.fz' ./2784453p.fits.fz
    printf '%s  %s\n' b37a7247fe007c6815c9767c3b9504d8ec5447aab07a53106f61700563c75725 2784453p.fits.fz | sha256sum -c -
    query="$bundle/benchmarks/scorecards/20261205_megacam_full_focal_plane_canfar/gaia_query.adql"
    curl -fsSL --retry 2 --max-time 180 --get 'https://gea.esac.esa.int/tap-server/tap/sync' \
      --data REQUEST=doQuery --data LANG=ADQL --data FORMAT=csv --data-urlencode "QUERY@$query" -o gaia.csv
    test "$(wc -l < gaia.csv)" -eq 17107
    grep -qi '^source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,bp_rp,ruwe' gaia.csv
    sha256sum gaia.csv "$query"
  fi
  curl -fsSL --retry 2 --max-time 180 \
    https://files.pythonhosted.org/packages/6a/d9/b6d64de54c6a8d27869e1225ce694145977b2ed0bb8f3f23cadd1f6aa06e/torchsky-0.6.0.tar.gz \
    -o release.tar.gz
  printf '%s  %s\n' 10f6d41c0d6517c19563f94f6f66ec7250151292d1610998da0b1be257e4c43e release.tar.gz | sha256sum -c -
  tar -xzf release.tar.gz
  sha256sum "$bundle/subject-overlay/"*.py
  cp "$bundle/subject-overlay/"*.py torchsky-0.6.0/src/torchsky/map/operators/
  tar -czf torchsky.tar.gz torchsky-0.6.0
  sha256sum torchsky.tar.gz
  cat > "$work/harness/pixi.toml" <<'TOML'
[workspace]
name = "megacam-mccd"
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
pytorch-cpu = ">=2.14"
numpy = ">=2"
scipy = "*"
[pypi-dependencies]
torchfits = "==1.3.3"
galsim = "==2.8.5"
astropy = ">=7"
TOML
  cat > "$work/harness/pyproject.toml" <<'TOML'
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"
[project]
name = "torchsky-harness"
version = "0.1.0"
TOML
else
  prev_sha=5a12d00dbf7f8899fcaf6d6ae00d6fa433ba9c808dadb515ea6fe27913dfbdd1
  printf '%s  %s\n' "$prev_sha" "$archive/harness.tar.gz" | sha256sum -c -
  for file in torchsky.tar.gz peers.tar.gz 2784453p.fits.fz gaia.csv; do
    cp "$archive/$file" "$work/input/$file"
  done
  awk '$2 == "torchsky.tar.gz" || $2 == "peers.tar.gz" || $2 == "2784453p.fits.fz" || $2 == "gaia.csv"' \
      "$archive/SHA256SUMS" > "$work/input/SHA256SUMS"
  (cd "$work/input" && sha256sum -c SHA256SUMS)
  tar -xzf "$archive/harness.tar.gz" -C "$work"
  tar -xzf "$work/input/peers.tar.gz" -C "$work"
  cp "$source_file" "$work/harness/benchmarks/bench_psf_mccd.py"
fi
cd "$work"

if [[ $device == cuda ]]; then
  nvidia-smi
  sed -i 's/^pytorch-cpu = /pytorch-gpu = /' "$work/harness/pixi.toml"
  # Pixi solves against the target platform, even on a live GPU worker.
  # Declare CUDA in the Linux solve and check the runtime after installation.
  printf '\n[system-requirements]\ncuda = "13.0"\n' >> "$work/harness/pixi.toml"
fi

check_device() {
  if [[ $device == cuda ]]; then
    "${run[@]}" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda").cpu())'
  fi
}

if [[ $marker == MOSAIC ]]; then
  cd "$work/harness"
  pixi install
  run=(pixi run --as-is -- python)
  check_device
  "${run[@]}" -m pip install --no-build-isolation --no-deps -e .
  "${run[@]}" scripts/install_subject.py "$work/input/torchsky.tar.gz"
  "${run[@]}" -m pip install 'piff==1.7.0' 'photutils==2.3.0'
  "${run[@]}" -m benchmarks.bench_psf_megacam_focal_plane --accuracy --device "$device" \
    --image "$work/input/2784453p.fits.fz" --gaia "$work/input/gaia.csv" --out "$work/score.json"
  sha256sum "$work/score.json" | sed 's/^/MOSAIC_SCORE_SHA256 /'
  gzip -nc "$work/score.json" | base64 -w 1000 | sed 's/^/MOSAIC_SCORE_BASE64 /'
  exit 0
fi

build_sparse2d() {
  local sparse_revision=b8a1976a534bf5cfe735198c9c4c0e3d9715a90b
  git clone --quiet --depth 1 --branch v3.0.3 https://github.com/CosmoStat/Sparse2D.git "$work/Sparse2D" &&
    test "$(git -C "$work/Sparse2D" rev-parse HEAD)" = "$sparse_revision" &&
    pixi exec --spec cfitsio --spec cmake --spec ninja --spec pkg-config --spec cxx-compiler -- \
      bash -c '
        set -euo pipefail
        export PKG_CONFIG_PATH="${CONDA_PREFIX:?}/lib/pkgconfig"
        cmake -G Ninja -S "$1/Sparse2D" -B "$1/sparse2d-build" \
          -DONLY_SPARSE=ON -DBUILD_PYBIND=OFF -DUSE_FFTW=OFF
        cmake --build "$1/sparse2d-build" --target mr_transform --parallel 3
      ' bash "$work"
}
if [[ $marker == MOSAIC_ABLATION ]]; then
  build_sparse2d || echo 'The MCCD Sparse2D build failed; the benchmark will record MCCD availability.' >&2
else
  build_sparse2d
fi
export PATH="$work/sparse2d-build/src:$PATH"

cd "$work/harness"
if [[ $archive == public ]]; then
  pixi install
  run=(pixi run --as-is -- python)
  check_device
else
  pixi install --locked -e bench
  run=(pixi run --as-is -e bench -- python)
  "${run[@]}" -m pip install --no-deps --no-index "$work/peers/"*.whl
fi
"${run[@]}" -m pip install --no-build-isolation --no-deps -e .
"${run[@]}" scripts/install_subject.py "$work/input/torchsky.tar.gz"
if [[ $marker == MOSAIC_ABLATION ]]; then
  "${run[@]}" -m pip install 'piff==1.7.0' 'photutils==2.3.0'
  "${run[@]}" -m pip install 'mccd==1.2.4' 'modopt==1.7.2' 'python-pysap==0.3.0' ||
    echo 'The MCCD peer installation failed; the benchmark will record MCCD availability.' >&2
  "${run[@]}" scripts/canfar/run_psf_megacam_ablation.py \
    --manifest "$bundle/campaigns/continuous_sky/protocol/in/psf_megacam_ablation_20261211.json" \
    --work "$work/cohort" --device "$device"
  exit 0
fi
"${run[@]}" -m pip install 'mccd==1.2.4' 'modopt==1.7.2' 'python-pysap==0.3.0'
"${run[@]}" -m benchmarks.bench_psf_mccd \
  --image "$work/input/2784453p.fits.fz" --gaia "$work/input/gaia.csv" --out "$work/out" \
  "${@:4}"
# Preserve the exact result through the job log while all writes stay on scratch.
if command -v jq >/dev/null; then
  jq -c 'del(.metrics[].star_residuals, .paired_measurable_support.metrics[]?.star_residuals,
    .training_ids, .reserved_ids)' "$work/out/shapes.json" | sed 's/^/MCCD_SCORE_SUMMARY /'
fi
sha256sum "$work/out/shapes.json" | sed 's/^/MCCD_SCORE_SHA256 /'
gzip -nc "$work/out/shapes.json" | base64 -w 1000 | sed 's/^/MCCD_SCORE_BASE64 /'
