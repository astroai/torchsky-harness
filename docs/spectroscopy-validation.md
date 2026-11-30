# Spectroscopy validation

Install the subject to test and record its identity with the harness installer. The
`parity-extras` environment carries Specutils. Run the tests with `-rs` to report
which other packages are available. The strict task requires each upstream
comparison to run and pass.

```sh
pixi run --locked -e parity-extras install-subject ../torchsky
TORCHSKY_DEVICE=cpu pixi run --locked -e parity-extras -- pytest -q -rs \
  tests/test_spectroscopy_parity.py tests/test_specutils_parity.py
TORCHSKY_DEVICE=cpu pixi run --locked -e parity-extras spectroscopy-parity-tests
```

For strict parity, provision the remaining upstream packages in the environment
before the final command. These upstream version references make the intended
comparison environment explicit. Set up the compiler and Python build tools
required by SpectraPy when placing it into the image.

```sh
pixi run --locked -e parity-extras -- python -m pip install \
  'specreduce==1.9.0' 'pyspeckit==1.0.4' 'linetools==0.3.2' 'spectral-cube==0.6.7' Cython
pixi run --locked -e parity-extras -- python -m pip install --no-build-isolation \
  'spectrapy @ git+https://gitlab.com/mcfuman/SpectraPy.git@1.0.1'
```

The astronomy SpectraPy 1.0.1 comes from Marco Fumana's upstream GitLab project.
The PyPI name `spectrapy` is owned by an unrelated project. [Upstream tag](https://gitlab.com/mcfuman/SpectraPy/-/tags/1.0.1)

The tests compare Specutils and Linetools flux-conserving rebinning on interior
bins, Specutils line flux and noise, Linetools continuum normalization and
equivalent width, PySpecKit radio velocity coordinates and Gaussian profiles,
Specreduce boxcar and Horne flux and variance, SpectralCube radio moments, and
SpectraPy rectification on an affine control with symmetric kernel sampling.
The SpectraPy comparison tests affine
reproduction with a single-precision tolerance for the upstream response.
It also checks TorchSky against the analytic affine value at double precision.
The independent dense overlap check verifies usable coverage, data
quality propagation, the adjoint, and the full covariance action on a small
batch with ascending and descending grids. Upstreams receive in-memory arrays
and metadata.

## CPU and CUDA throughput

```sh
pixi run --locked -e test install-subject ../torchsky
pixi run --locked -e test bench-spectroscopy --device cpu --workload medium \
  --batch-rows 256 --runs 5 --warmups 1 --json-out benchmark_results/spectroscopy-cpu.json

# On a CUDA 13 host
pixi run --locked -e cuda-bench install-subject ../torchsky
pixi run --locked -e cuda-bench bench-spectroscopy --device cuda --workload cube \
  --batch-rows 256 --runs 5 --warmups 1 --json-out benchmark_results/spectroscopy-cuda.json
```

The presets are `cube` (shared grid across spaxels), `echelle` (separate grids
for orders), `medium` (shared grid across fibers), and `low` (varying grids
with 102 input channels). `--rows`, `--bins`, and `--output-bins` override each
shape. `--batch-rows` bounds rows passed to the response in each chunk. The
full synthetic input stays resident during timing. The rebin benchmark checks
flux values on independently computed interval overlaps and checks integrated
flux before timing. It records subject identity, elapsed samples, median,
spectra and input samples per second, and fresh-process peak RSS. CUDA results
also include peak allocated CUDA memory and its growth during planning and
execution. `planned_reuse` reports preparation time separately. `legacy` loops
through rows for per-row geometry because the legacy call accepts one shared
input grid. The compared output is the finite, fully covered flux plane.

The [CANFAR scorecard](../benchmarks/scorecards/20261128_spectroscopy_canfar.json)
records five timings per method and workload from one H100 NVL MIG 1g.12gb
host with four CPU threads. Reuse delivered 2.28×, 5.96×, 15.85×, and 1.66×
the CPU throughput for cube, echelle, medium, and low-resolution workloads.
These timings use resident arrays. The initial
[H100 run](../benchmarks/scorecards/20261126_spectroscopy_h100.json) used the
same benchmark settings.

The same scorecard records an individual two-million-sample spectrum.
In float32 the reusable response had a maximum absolute error of
`4.34e-8` across the 13 dense reference bins, and an integrated flux error of
`2.39e-11`. Its resident CUDA apply took 0.80 ms median.

The paired native-model benchmark times a three-tap LSF, masked bin moments,
and a weighted three-component fit at 128, 1,024, and 4,096 spectra with
2,048 samples each. At the largest size, CUDA achieved 13.37×, 12.02×, and
1.10× CPU throughput, respectively. CPU fit throughput was higher at the
two smaller sizes. The largest absolute CUDA coefficient error was
`7.2e-7` in float32 against the injected coefficients. Run
`bench_spectroscopy_model` through the CANFAR runner's `model` role.

For CANFAR, stage versioned `torchsky.tar.gz` and `torchsky-harness.tar.gz`
snapshots with one package directory per archive. Put the public SPHEREx
fixture below in the run directory as `torchsky-spherex-qr3-cutout.fits`.
Run [run_spectroscopy.sh](../scripts/canfar/run_spectroscopy.sh) with
`SPECTROSCOPY_RUN_DIR` and the desired role from the script. Each role gets
a fresh scratch checkout and claims its log names in the results directory.
To replay existing archives, set `SPECTROSCOPY_SOURCE_DIR` to the directory
with both archives and choose a fresh results directory. The runner hashes
both sources and records per-gate statuses, raw logs, and timing JSON.
[Spectral FITS WCS conformance](spectroscopy-wcs-conformance.md).

## Survey-scale streaming

```sh
pixi run --locked -e cuda-bench -- python -m torchsky_harness.benchmarks.bench_spectroscopy_streaming \
  --device cuda --workload medium --json-out benchmark_results/spectroscopy-stream-medium.json
pixi run --locked -e cuda-bench -- python -m torchsky_harness.benchmarks.bench_spectroscopy_streaming \
  --device cuda --workload low --json-out benchmark_results/spectroscopy-stream-low.json
```

The generated workloads cover a 2,048 × 2,048 × 4,096 spectral cube,
30 million 3,000-channel spectra, and a billion 102-channel spectra. Each
source shard is generated on the execution device
and split into blocks with at most 32 MiB of input payload by default. The
total allocation also includes the source shard, outputs, and response
workspace. The benchmark records peak CUDA allocation and checks each
integrated value, usable-channel fraction, inverse variance, validity mask,
and source ID against the pairwise sum on a shared grid. Timing includes
generation and the reference checks.

The CANFAR H100 run processed the generated cube in 25.1 s, the
30-million-spectrum input in 131.1 s, and the billion-spectrum input in
149.1 s. Each run validated every output sample with zero mismatches and
allocated less than 254 MiB of CUDA memory at peak. The benchmark reports
host RSS and the input payload separately.

## FITS ingest, output, and restart

```sh
pixi run --locked -e cuda-bench -- python -m torchsky_harness.benchmarks.bench_spectroscopy_io \
  --device cuda --work-dir /scratch/torchsky-spectroscopy-io \
  --desi-coadd /path/to/coadd-sv1-bright-10378.fits --arm B --rows 1024 --batch-rows 128
```

The harness measures FITS read, input transfer, response build and apply,
output transfer, and FITS write separately. It reads back the projected
files and compares their flux, variance, coverage, flags, and source
identifiers with a direct two-channel integral. A second run resumes at an
existing verified FITS shard and compares all persisted output arrays and
identifiers to the uninterrupted run. The `cube` workload drives a
synthetic spatial strip through the same FITS operations.

The archive test processed all 167 spectra in the B-arm file with a maximum
batch of 128. CPU and CUDA each reproduced both output shards exactly after
resuming. The uninterrupted runs took 0.16 s and 0.35 s respectively,
including response setup, validation, and output. The filesystem cache state
was uncontrolled. The scorecard includes every timing stage.
[DESI DR1 archive and mirrors](https://data.desi.lbl.gov/doc/access/).

## SPHEREx archive canary

The 2026-11-26 canary used the IRSA QR3 Level 2 cutout for observation
`2026W21_2A_0001_2`, detector 1, at ICRS `(337.8783221, -5.1891588)` degrees.
The archive thumbnail is requested with `size=0.025` degrees.
[IRSA archive access and cutout format](https://caltech-ipac.github.io/spherex-archive-documentation/spherex-data-access/)

```sh
curl --fail --location --output /tmp/spherex-qr3-cutout.fits \
  'https://irsa.ipac.caltech.edu/ibe/data/spherex/qr3/level2/2026W21_2A/l2b-v27-2026-268/1/level2_2026W21_2A_0001_2D1_spx_l2b-v27-2026-268.fits?center=337.8783221,-5.1891588&size=0.025'
pixi run --locked -e parity-extras -- python -c '
import torch
from torchsky.spectral_survey import read_spherex_exposure

exposure = read_spherex_exposure("/tmp/spherex-qr3-cutout.fits", include_epsf=True)
print(exposure.observation_id, exposure.image.shape, int(exposure.valid.sum()))
print(exposure.detector_origin_xy, exposure.epsf.stamps.shape)
pixel = torch.tensor([[7.0, 7.0]], dtype=torch.float64)
print(exposure.visualization_wcs.pixel_to_world(pixel))
'
```

The downloaded file had SHA-256
`9940fcb6335238d50a2c0f60e58918396fba5b587134aa756d4b62fddc8af8f5`.
TorchFITS read `IMAGE`, `FLAGS`, `VARIANCE`, `ZODI`, `EPSF`, and `WCS-WAVE`.
The installed TorchSky subject reported a 15×15 image with 225 usable pixels
under the default flag policy, detector origin `(872, 1212)`, 441 33×33 ePSF
stamps, and approximate central-pixel wavelength and bandwidth of 0.8688 µm
and 0.0219 µm from the visualization WCS. Science wavelength and bandwidth
require the corresponding standalone calibration file.

## Survey inputs

The archive gate checks all three resolution matrices in the DESI DR1 Iron
coadd for HEALPix 10378. Each matrix is a DIA buffer whose tap coefficients
are indexed by input channel. The reference uses SciPy's DIA multiply.
[DESI coadd file model](https://desidatamodel.readthedocs.io/en/25.3/DESI_SPECTRO_REDUX/SPECPROD/healpix/SURVEY/PROGRAM/PIXGROUP/PIXNUM/coadd-SURVEY-PROGRAM-PIXNUM.html)

For Gaia DR3, the archive test uses continuum-normalized RVS spectra from the
official bulk CSV distribution. A short TorchFITS round trip verifies the
vector ingest, source IDs, per-channel variances, and 846 to 870 nm grid.
[Gaia DR3 RVS sampling](https://gea.esac.esa.int/archive/documentation/GDR3/Data_analysis/chap_cu8par/sec_cu8par_data/ssec_cu8par_data_rvs.html)

Gaia DR4 actual-product certification requires released epoch products and
metadata. AIP listed availability from 2026-12-02 when this canary ran.
Record the release, product subtype, downloaded checksums, and the Gaia
calibration reference when validating archive data.
[Gaia data releases at AIP](https://gaia.aip.de/cms/data/catalogues/)

The archive parity case uses the 9.8 MB ALMA 7 m ACA M33 CO(2–1) tutorial cutout.
Set `TORCHSKY_ALMA_M33_CUBE` to the downloaded FITS file and run
`tests/test_spectroscopy_archive.py`. The reference cube receives the same
in-memory pixels and header read through TorchFITS. [ALMA M33 data](https://zenodo.org/records/4021108).

The QR3 calibrated case loads the released v5 wavelength and bandwidth maps
for the same detector. It checks the original detector window and recovers an
injected native ePSF amplitude on the actual exposure pixels. The DR1 HiPS
case uses tile 445 to check its published wavelengths and masked dichroic
channels. [IRSA HiPS tutorial](https://caltech-ipac.github.io/irsa-tutorials/spherex-hipscube/).

The repeat-visit gate registers QR3 and DR1 detector-1 cutouts of the same
field. It compares the sparse native response to a dense SciPy calculation
and recovers overlapping artificial sources using each exposure's archived
ePSF, wavelength map, variance and usable mask. Its triangular bandpass is an
injection control with a known response. Science throughput and absolute flux
calibration use the calibration appropriate to the observation.

The ESO test uses the stacked high-resolution ESPRESSO spectrum
`ADP.2021-04-12T12:27:33.887` and checks conservative integration across the
valid samples of its single FITS table vector.
[ESO archive example](https://archive.eso.org/programmatic/HOWTO/jupyter/query-ancillary-files/query-ancillary-files.html#Example-2:-The-ESPRESSO-ancillary-files).
