#!/usr/bin/env bash
# Run a source-snapshot spectroscopy gate on CANFAR. Each role writes its own logs.
set -euo pipefail

role=${1:?role must be core, typing, parity, archives, cuda, stream, io, model, wcs, or wcs-cuda}
out=${SPECTROSCOPY_RUN_DIR:?SPECTROSCOPY_RUN_DIR must point to the results directory}
source_dir=${SPECTROSCOPY_SOURCE_DIR:-$out}
scratch=${SCRATCH:-/scratch}/src/sfabbro
mkdir -p "$scratch/spectroscopy-cache/pixi" "$scratch/spectroscopy-cache/uv"
if ! mkdir "$out/.${role}.started"; then
    printf 'Cannot claim the %s role in %s. Use a fresh results directory.\n' "$role" "$out" >&2
    exit 1
fi
work=$(mktemp -d "$scratch/spectroscopy-${role}.XXXXXX")
export PIXI_CACHE_DIR="$scratch/spectroscopy-cache/pixi" UV_CACHE_DIR="$scratch/spectroscopy-cache/uv"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export TORCHSKY_SAMPLE_CACHE="$work/samples" MPLBACKEND=Agg
unset PYTHONPATH
exec > >(tee "$out/${role}-session.log") 2>&1
trap 'rc=$?; printf "{\"exit\":%s}\n" "$rc" > "$out/${role}-status.json"; exit "$rc"' EXIT
cd "$work"
sha256sum "$source_dir/torchsky.tar.gz" "$source_dir/torchsky-harness.tar.gz"
tar -xzf "$source_dir/torchsky.tar.gz"
tar -xzf "$source_dir/torchsky-harness.tar.gz"

failed=0
gate() {
    local name=$1 rc=0
    shift
    printf 'Running %s\n' "$name"
    "$@" > "$out/${role}-${name}.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$name" "$rc" | tee -a "$out/${role}-gates.tsv"
    if [[ $rc != 0 ]]; then
        tail -45 "$out/${role}-${name}.log"
        failed=1
    fi
}

install_harness_subject() {
    local lane=$1
    pixi run --as-is -e "$lane" -- python -m pip install -e . --no-deps --no-build-isolation
    pixi run --as-is -e "$lane" -- python scripts/install_subject.py "$source_dir/torchsky.tar.gz"
}

benchmark_wcs() {
    local lane=$1 device=$2
    pixi run --as-is -e "$lane" -- python \
        -m torchsky_harness.benchmarks.bench_wcs_spectral_temporal --device "$device" \
        --n-points 1000000 --runs 5 --skip-temporal --spectral-cases FREQ,WAVE-LOG,WAVE-F2W,WAVE-GRA \
        --json-out "$out/${device}-wcslib-throughput.json"
}

fetch_desi_coadd() {
    local destination=$1
    if [[ -s $out/desi-dr1-coadd.fits ]]; then
        cp "$out/desi-dr1-coadd.fits" "$destination"
    else
        curl --fail --location --remove-on-error --max-time 120 --retry 2 \
            --output "$destination" \
            'https://desidata.s3.amazonaws.com/dr1/spectro/redux/iron/healpix/sv1/bright/103/10378/coadd-sv1-bright-10378.fits' || return
    fi
    printf '%s  %s\n' a7551354fd89cd0c154e2ecb110e078e6350d9bc4bec61d4c9df9bfc92a0201f "$destination" | sha256sum -c -
}

case "$role" in
    core)
        cd "$work/torchsky"
        git init -q
        pixi install --frozen -e default -e test -e docs -e test-torch-min
        mkdir -p "$work/wheels"
        export CMAKE_BUILD_PARALLEL_LEVEL=4
        pixi run --as-is -e test -- python -m pip wheel --no-deps --no-build-isolation . --wheel-dir "$work/wheels"
        for lane in default test docs test-torch-min; do
            pixi run --as-is -e "$lane" -- python -m pip install --no-deps "$work/wheels"/torchsky-*.whl
        done
        # The core test conftest prepends src/ to import the snapshot. Make the
        # native extension built from that snapshot available on this path too.
        pixi run --as-is -e test -- python -c \
            'import importlib.util, shutil; spec = importlib.util.find_spec("torchsky._cpp_ext"); assert spec and spec.origin; shutil.copy2(spec.origin, "src/torchsky")'
        gate fit-extras pixi run --as-is -e test -- python -m pip install 'torchregress==0.3.0' 'torchgaiaxp==0.3.0'
        gate preflight pixi run --as-is preflight-push
        gate typecheck pixi run --as-is -e test -- pyright
        gate api-manifest pixi run --as-is api-manifest-check
        gate correctness pixi run --as-is -e test -- pytest -o addopts= -p no:cacheprovider -q \
            tests/test_spectral.py tests/test_spectral_response.py tests/test_spectral_measure.py \
            tests/test_spectral_fit.py tests/test_spectral_workflows.py tests/test_spectral_survey.py \
            tests/test_gaia_spectral_survey.py tests/test_spectrophotometry.py tests/test_redshift.py \
            tests/test_log_lambda.py tests/test_wcs_spectral.py tests/test_wcs_tabular.py \
            tests/test_wcs_core.py tests/test_wcs_api.py tests/test_wcs_axis_permutations.py \
            tests/test_write_cube_fits.py tests/test_map_ifu_cube.py tests/test_map_cube_spectral_axis.py
        gate minimum-torch pixi run --as-is -e test-torch-min -- pytest -o addopts= -p no:cacheprovider -q \
            tests/test_spectral_response.py tests/test_spectral_measure.py tests/test_spectral_fit.py \
            tests/test_spectral_workflows.py tests/test_wcs_spectral.py tests/test_wcs_tabular.py
        gate wcs-regression env OMP_NUM_THREADS=2 pixi run --as-is -e test -- pytest -o addopts= -p no:cacheprovider -q -n 3 \
            -m 'not performance' tests/test_wcs_*.py
        gate docs pixi run --as-is docs-contract
        for example in native_spectroscopy radio_spectral_cube stream_survey_spectra; do
            gate "$example" pixi run --as-is -e test -- python "examples/$example.py"
        done
        gate refine-optical-line pixi run --as-is -e test -- python examples/native_spectroscopy.py --refine-line
        gate spherex-qr3 pixi run --as-is -e test -- python examples/stream_survey_spectra.py \
            --spherex "$out/torchsky-spherex-qr3-cutout.fits"
        gate manga-example pixi run --as-is -e test -- python examples/manga_ifu_cube.py
        ;;
    typing)
        cd "$work/torchsky"
        git init -q
        pixi install --frozen -e default -e test
        gate preflight pixi run --as-is preflight-push
        gate typecheck pixi run --as-is -e test -- pyright
        gate mixed-wcs pixi run --as-is -e test -- pytest -q -p no:cacheprovider \
            tests/test_wcs_tabular.py -k multiple_tabular_mixed
        ;;
    parity)
        cd "$work/torchsky-harness"
        git init -q
        pixi install --frozen -e parity-extras
        install_harness_subject parity-extras
        gate preflight pixi run --as-is -e parity-extras preflight
        for dependency in specreduce==1.9.0 pyspeckit==1.0.4 linetools==0.3.2 spectral-cube==0.6.7 Cython; do
            gate "install-${dependency%%=*}" pixi run --as-is -e parity-extras -- python -m pip install "$dependency"
        done
        gate install-spectrapy pixi run --as-is -e parity-extras -- python -m pip install --no-build-isolation \
            'spectrapy @ git+https://gitlab.com/mcfuman/SpectraPy.git@1.0.1'
        export TORCHSKY_DEVICE=cpu TORCHSKY_HARNESS_REQUIRE_GATES=1
        gate strict-parity pixi run --as-is -e parity-extras -- pytest -q -rs -p no:cacheprovider \
            tests/test_spectroscopy_parity.py tests/test_specutils_parity.py tests/test_wcs_spectral.py
        alma="$work/alma-m33.fits"
        gate alma-download curl --fail --location --remove-on-error --max-time 120 --output "$alma" \
            'https://zenodo.org/records/4021108/files/M33_Brick1Tile1_12CO21_0p7kms.image.pbcor_K.cutout.fits'
        export TORCHSKY_ALMA_M33_CUBE="$alma"
        gate alma-moments pixi run --as-is -e parity-extras -- pytest -q -rs -p no:cacheprovider \
            tests/test_spectroscopy_archive.py -k alma
        ;;
    archives)
        cd "$work/torchsky-harness"
        pixi install --frozen -e parity-extras
        install_harness_subject parity-extras
        export TORCHSKY_HARNESS_REQUIRE_GATES=1
        export TORCHSKY_SPHEREX_DR1_CUBE="$work/spherex-dr1-hips.fits"
        export TORCHSKY_SPHEREX_QR3_CALIBRATION="$work/spherex-qr3-cal.fits"
        export TORCHSKY_SPHEREX_QR3_CUTOUT="$out/torchsky-spherex-qr3-cutout.fits"
        export TORCHSKY_SPHEREX_DR1_REPEAT="$work/spherex-dr1-repeat.fits"
        export TORCHSKY_DESI_DR1_COADD="$work/desi-dr1-coadd.fits"
        export TORCHSKY_GAIA_DR3_RVS_CSV="$work/gaia-dr3-rvs.csv.gz"
        export TORCHSKY_ESPRESSO_SPECTRUM="$work/eso-espresso-spectrum.fits"
        aws=https://nasa-irsa-spherex.s3.us-east-1.amazonaws.com
        gate spherex-dr1-download curl --fail --location --remove-on-error --max-time 150 \
            --output "$TORCHSKY_SPHEREX_DR1_CUBE" \
            "$aws/dr1/hips5_cube/hips_20261026/Norder5/Dir0/Npix445_cube.fits"
        gate spherex-qr3-cal-download curl --fail --location --remove-on-error --max-time 90 \
            --output "$TORCHSKY_SPHEREX_QR3_CALIBRATION" \
            "$aws/qr3/spectral_wcs/cal-swcs-v5-2026-191/1/spectral_wcs_D1_spx_cal-swcs-v5-2026-191.fits"
        gate spherex-dr1-repeat-download curl --fail --location --remove-on-error --max-time 90 \
            --output "$TORCHSKY_SPHEREX_DR1_REPEAT" \
            'https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/2025W21_2C/l2b-v27-2026-199/1/level2_2025W21_2C_0091_4D1_spx_l2b-v27-2026-199.fits?center=337.8783221,-5.1891588&size=0.025'
        gate desi-dr1-download fetch_desi_coadd "$TORCHSKY_DESI_DR1_COADD"
        gate gaia-dr3-rvs-download curl --fail --location --remove-on-error --max-time 90 \
            --output "$TORCHSKY_GAIA_DR3_RVS_CSV" \
            'https://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/rvs_mean_spectrum/RvsMeanSpectrum_010235-012597.csv.gz'
        gate espresso-download curl --fail --location --remove-on-error --max-time 90 \
            --output "$TORCHSKY_ESPRESSO_SPECTRUM" \
            'https://dataportal.eso.org/dataPortal/file/ADP.2021-04-12T12:27:33.887'
        for sample in "$TORCHSKY_SPHEREX_DR1_CUBE" "$TORCHSKY_SPHEREX_QR3_CALIBRATION" \
            "$TORCHSKY_SPHEREX_QR3_CUTOUT" "$TORCHSKY_SPHEREX_DR1_REPEAT" "$TORCHSKY_DESI_DR1_COADD" \
            "$TORCHSKY_GAIA_DR3_RVS_CSV" "$TORCHSKY_ESPRESSO_SPECTRUM"; do
            if [[ -s $sample ]]; then sha256sum "$sample"; fi
        done > "$out/archives-inputs.sha256"
        gate survey-products pixi run --as-is -e parity-extras -- pytest -q -rs -p no:cacheprovider \
            tests/test_spectroscopy_archive.py -k 'not alma'
        gate spherex-projection-example pixi run --as-is -e parity-extras -- python \
            "$work/torchsky/examples/stream_survey_spectra.py" --spherex "$TORCHSKY_SPHEREX_QR3_CUTOUT" \
            --calibration "$TORCHSKY_SPHEREX_QR3_CALIBRATION" --inject-sources
        ;;
    cuda)
        cd "$work/torchsky-harness"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        pixi install --frozen -e cuda-bench
        install_harness_subject cuda-bench
        gate device-correctness pixi run --as-is -e cuda-bench -- pytest -o addopts= -p no:cacheprovider -q \
            "$work/torchsky/tests/test_spectral_response.py" "$work/torchsky/tests/test_spectral_measure.py" \
            "$work/torchsky/tests/test_spectral_fit.py" "$work/torchsky/tests/test_spectral_survey.py" \
            "$work/torchsky/tests/test_spectral_workflows.py"
        gate device-wcs pixi run --as-is -e cuda-bench -- pytest -o addopts= -p no:cacheprovider -q \
            "$work/torchsky/tests/test_wcs_tabular.py" \
            -k 'cuda or repeated_index or independent_coupled or multiple_tabular_mixed'
        for example in native_spectroscopy radio_spectral_cube stream_survey_spectra; do
            gate "$example" pixi run --as-is -e cuda-bench -- python "$work/torchsky/examples/$example.py" --device cuda
        done
        for device in cpu cuda; do
            for workload in cube echelle medium low; do
                gate "${device}-${workload}" pixi run --as-is -e cuda-bench -- python \
                    -m torchsky_harness.benchmarks.bench_spectroscopy --device "$device" --workload "$workload" \
                    --threads 4 --batch-rows 256 --runs 5 --warmups 2 --json-out "$out/${device}-${workload}.json"
            done
        done
        gate cuda-echelle-single pixi run --as-is -e cuda-bench -- python \
            -m torchsky_harness.benchmarks.bench_spectroscopy --device cuda --workload echelle \
            --rows 1 --bins 2000000 --output-bins 1500000 --batch-rows 1 --runs 3 --warmups 1 \
            --methods planned_reuse --json-out "$out/cuda-echelle-single.json"
        gate cuda-fit-extra pixi run --as-is -e cuda-bench -- python -m pip install 'torchregress==0.3.0'
        gate cuda-fit-nonlinear pixi run --as-is -e cuda-bench -- python \
            "$work/torchsky/examples/native_spectroscopy.py" --device cuda --refine-line
        gate cuda-tied-gaussian pixi run --as-is -e cuda-bench -- pytest -o addopts= -p no:cacheprovider -q \
            "$work/torchsky/tests/test_spectral_fit.py" -k 'tied_gaussian_multiplet or native_gaussian_refinement'
        ;;
    stream)
        cd "$work/torchsky-harness"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        pixi install --frozen -e cuda-bench
        install_harness_subject cuda-bench
        gate cpu-stream-smoke pixi run --as-is -e cuda-bench -- python \
            -m torchsky_harness.benchmarks.bench_spectroscopy_streaming --device cpu \
            --workload low --rows 10001 --batch-bytes 32768 --json-out "$out/cpu-stream-smoke.json"
        for workload in cube medium low; do
            gate "cuda-stream-${workload}" pixi run --as-is -e cuda-bench -- python \
                -m torchsky_harness.benchmarks.bench_spectroscopy_streaming --device cuda \
                --workload "$workload" --json-out "$out/cuda-stream-${workload}.json"
        done
        ;;
    io)
        cd "$work/torchsky-harness"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        pixi install --frozen -e cuda-bench
        install_harness_subject cuda-bench
        target="$work/desi-dr1-coadd.fits"
        gate desi-dr1-download fetch_desi_coadd "$target"
        for device in cpu cuda; do
            gate "$device-cube" pixi run --as-is -e cuda-bench -- python \
                -m torchsky_harness.benchmarks.bench_spectroscopy_io --device "$device" --work-dir "$work/io" \
                --workload cube --rows 263 --channels 103 --batch-rows 64 --json-out "$out/io-$device-cube.json"
            gate "$device-desi" pixi run --as-is -e cuda-bench -- python \
                -m torchsky_harness.benchmarks.bench_spectroscopy_io --device "$device" --work-dir "$work/io" \
                --desi-coadd "$target" --arm B --rows 1024 --batch-rows 128 --json-out "$out/io-$device-desi.json"
        done
        ;;
    model)
        cd "$work/torchsky-harness"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        pixi install --frozen -e cuda-bench
        install_harness_subject cuda-bench
        benchmark=benchmarks/bench_spectroscopy_model.py
        for device in cpu cuda; do
            for rows in 128 1024 4096; do
                gate "$device-$rows" pixi run --as-is -e cuda-bench -- python "$benchmark" \
                    --device "$device" --rows "$rows" --json-out "$out/model-$device-$rows.json"
            done
        done
        ;;
    wcs)
        cd "$work/torchsky-harness"
        git init -q
        pixi install --frozen -e parity-extras
        install_harness_subject parity-extras
        gate table-preflight pixi run --as-is -e parity-extras -- ruff check \
            "$work/torchsky/src/torchsky/wcs/_table_header.py" \
            "$work/torchsky/src/torchsky/wcs/core.py" \
            "$work/torchsky/tests/test_wcs_spectral.py" "$work/torchsky/tests/test_spectral_workflows.py"
        gate table-and-spectrum-workflows pixi run --as-is -e parity-extras -- pytest \
            -o addopts= -p no:cacheprovider -q "$work/torchsky/tests/test_wcs_spectral.py" \
            "$work/torchsky/tests/test_wcs_tabular.py" "$work/torchsky/tests/test_spectral_workflows.py"
        gate spectral-wcslib-parity pixi run --as-is -e parity-extras -- pytest -q \
            -p no:cacheprovider tests/test_wcs_spectral.py
        gate spectral-wcslib-throughput benchmark_wcs parity-extras cpu
        ;;
    wcs-cuda)
        cd "$work/torchsky-harness"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        pixi install --frozen -e cuda-bench
        install_harness_subject cuda-bench
        gate install-astropy pixi run --as-is -e cuda-bench -- python -m pip install 'astropy==8.0.2'
        gate cpu-spectral-wcslib-throughput benchmark_wcs cuda-bench cpu
        gate cuda-spectral-wcslib-throughput benchmark_wcs cuda-bench cuda
        ;;
    *) printf 'Unknown spectroscopy role %s\n' "$role" >&2; exit 2 ;;
esac

exit "$failed"
