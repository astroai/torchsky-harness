# Spectral FITS WCS conformance

This inventory covers the TorchSky WCS used by spectroscopy and cube workflows.
The acceptance assertions below give units, tolerance, fixture, and test ID where
available. An assertion threshold is a gate. An observed error is reported
separately when the run recorded one.
The default float64 `torch.testing.assert_close` tolerance is `rtol=1e-7,
atol=1e-7` in the units being compared. [PyTorch testing tolerances](https://docs.pytorch.org/docs/2.9/testing.html)

## Standards and execution

- FITS Paper I defines pixel origin, the PC/CD linear transform, alternate
  versions, and the table-image and pixel-list encodings. Paper II defines
  celestial coordinates used alongside spectral axes. [Paper I, §§2–3 and Table 2](https://doi.org/10.1051/0004-6361:20021326) · [Paper II](https://arxiv.org/abs/astro-ph/0207413)
- FITS Paper III defines spectral types and units, compound and grism
  algorithms, lookup tables, reference systems, and spectral keywords in tables.
  The FITS time paper defines independent time-coordinate metadata and scales.
  Polarization follows the FITS Standard's conventional integer STOKES codes.
  [Paper III, §§2–8](https://doi.org/10.1051/0004-6361:20053818) · [FITS time coordinates](https://doi.org/10.1051/0004-6361/201424653) · [FITS Standard 4.0](https://fits.gsfc.nasa.gov/fits_standard.html)
- WCSLIB is the independent pixel/world comparator through `astropy.wcs`.
  Astropy units and Doppler equivalencies serve as conversion comparators.
  TorchFITS handles FITS and binary-table I/O for both test sides. The WCSLIB
  source also defines the AIPS translation used for compatibility.
  [WCSLIB spectral algorithms and AIPS translation](https://raw.githubusercontent.com/astropy/astropy/main/cextern/wcslib/C/spc.c)

Run the gates on CANFAR using the source archives under `SPECTROSCOPY_RUN_DIR`.
The runner records archive SHA-256 values, installs the subject, and writes gate
logs and exit codes. The `core` role runs the named core tests and the WCS
regression suite. The `parity` role runs Harness `tests/test_wcs_spectral.py`
against the installed subject. The `cuda` role exercises the device gate.
[CANFAR spectroscopy runner](../scripts/canfar/run_spectroscopy.sh)

- Stage 03 core correctness finished with 293 passes, 27 skips, and one ERFA
  date warning. It included the table-header, spectral domain, and packed
  single-group cases. The combined Harness parity gate recorded 62 passes and
  two failures in the PySpecKit interpolation and SpectraPy rectification
  comparisons. The WCSLIB spectral cases had no failures in that run. The
  separate ALMA archive gate passed. Stage 03 TorchSky source archive SHA-256
  `167c088c9dd83726039b4a67477c6c760f4f2fdc2a17ac7b643d8c4b5139d3b5`.
- Stage 04 adds the repeated-index and independent packed-group regressions, the
  published SPHEREx DR1 cube check, the expanded WCS regression, and the
  minimum-Torch gate. The Harness strict parity and ALMA archive gates passed.
  The H100 NVL device-WCS gate also passed. The broad core WCS regression
  reported 1,182 passes, 56 skips, and three native TPV inverse failures.
  Its first DR1 fixture expected `PS4_1`, which was absent in the published
  file. Stage 04 source archives have SHA-256
  `13e88108286474ce19a20c075700792f68097b5b4f129a06e82fff320e818a8a`
  (TorchSky) and
  `9bb7b42aa0f955499020ca9d5c62d860b741d32a78bd2e4e51e0ac9d675fafbe`
  (Harness).
- Stage 05 recorded 303 core correctness passes and 31 skips, 130 minimum-Torch
  passes and 21 skips, 1,185 WCS regression passes and 56 skips, and 88 strict
  Harness parity passes. Five archived
  product tests passed for SPHEREx DR1, SPHEREx QR3 with the release-matched
  calibration, DESI, Gaia DR3 RVS, and ESPRESSO. The Stage 05 TorchSky source
  archive SHA-256 is
  `d4e2ea55b236b89ac82c94ad96e62eb8e5160966e655cc807041b31ab2232cd4`.
  [Stage 05 measurements and input hashes](../benchmarks/scorecards/20261127_spectroscopy_canfar.json)
- Stage 06 completed 118 core table and spectrum workflow cases with five
  device or optional skips and 90 WCSLIB spectral parity cases. The subject
  source archive SHA-256 is
  `8e788193a943e124362ceeed803a91209a5ccf65d5c649250b217813e8561c82`.
- The November 28 CANFAR snapshot passed 1,212 core WCS regressions and 112
  strict harness cases. Nine new mixed-group cases passed on the final
  typed snapshot. They use both FITS origins, negative/permuted CD, batch
  broadcasting, and invalid/rank-deficient constraint cases. The fixtures
  compare solved pixels at `1e-8 px` absolute and world values at
  `1e-9` absolute in axis units.
  [CANFAR scorecard and source hashes](../benchmarks/scorecards/20261128_spectroscopy_canfar.json)

The matched timing run evaluated one million resident coordinates per
direction on an H100 and its four-thread host. Across `FREQ`, `WAVE-LOG`,
`WAVE-F2W`, and `WAVE-GRA`, CUDA performed 3.76–10.98× faster than the
TorchSky CPU path and 3.70–7.69× faster than CPU WCSLIB. Inverse differences
were at most `3.11e-12 px` on those inputs. The scorecard records timings,
units, and errors by algorithm and direction.

The Stage 04 H100 device-WCS selector includes the explicit CUDA
`test_tabular_axis_cuda_matches_cpu` and `test_coupled_tabular_wcs_cuda_roundtrip`
cases. The coupled case compares float64 results to CPU at `1e-10` absolute
in world units and gates the GPU inverse at `1e-8 px` absolute. The repeated
index and independent packed-group regressions selected in the same gate
use CPU tensors. A dedicated CUDA replay of those packed cases and MPS
parity across these families remain open.

## Algorithms, units, and domains

- **Linear and alternate axes.** All ten Paper III types have a checked analytic
  center and half-pixel boundary fixture. The default units are `FREQ` (Hz),
  `ENER` (J), `WAVN` (m⁻¹), `WAVE` and `AWAV` (m), `VRAD`, `VOPT`, and
  `VELO` (m/s), and dimensionless `ZOPT` and `BETA`. Core
  `tests/test_wcs_spectral.py::test_spectral_alternate_types_si_units_and_boundaries`
  tests alternate metadata isolation and serialization and gates edges at
  `rtol=2e-15, atol=0`. The descending one-channel fixture has edges 11 and
  9 Hz. The Harness origin 0/1 linear case compares WCSLIB with world and
  inverse absolute tolerances of `1e-12` and `1e-9 px`, respectively, plus
  NumPy's default relative tolerance. Core
  `tests/test_spectral.py::test_spectral_axis_from_header_matches_astropy_algorithms`
  compares linear PC × CDELT, `WAVE-F2W`, `WAVE-V2W`, and `WAVE-LOG` center
  reconstruction at `rtol=1e-11, atol=0`. [Paper III, Table 1](https://arxiv.org/pdf/astro-ph/0507293)
- **Units, air, and rest parameters.** Harness
  `test_spectral_frequency_wavelength_energy_match_astropy_units`,
  `test_spectral_wavenumber_matches_astropy_units`, and
  `test_spectral_velocity_conventions_match_astropy` use the Astropy
  equivalencies for m, eV, cm⁻¹, and the radio, optical, and relativistic velocity
  conventions at `rtol=1e-12`. Core
  `test_spectral_air_wavelength_roundtrip_and_conversion` checks Å-valued
  air/vacuum closure at `rtol=1e-12, atol=1e-8 Å` and the Harness
  `test_wcs_awav_1d_matches_astropy` compares against WCSLIB after converting
  Å to m at `rtol=1e-10, atol=1e-18 m`. `RESTFRQ` is in Hz and `RESTWAV`
  is vacuum metres. Core tests check both rest inputs and alternate isolation.
  Header parsing recognizes the older `RESTFREQ` spelling. Exhaustive checks
  for rest-key precedence, absent rest values, and FITS unit spellings remain
  open. [Paper III, §§3.4.4 and 4](https://arxiv.org/pdf/astro-ph/0507293)
- **Signed physical domains.** Core
  `test_signed_spectral_conversion_domains` checks valid signed samples and
  NaN outside the open physical intervals. Positive frequency permits
  `VRAD<c`, `VOPT>−c`, `|VELO|<c`, `ZOPT>−1`, and `|BETA|<1`.
  Radio velocity can be less than `−c` and optical velocity can exceed `c`.
  `test_relativistic_spectral_inverse_handles_extreme_frequency_ratios`
  exercises frequency ratios `1e-250` and `1e250`. The values round to the
  ±1 beta limits in float64. Reciprocal WCS singularities for `WAVE-F2W` and
  `FREQ-W2F` return NaN. A plain affine header still describes an affine
  coordinate, so the physical conversion tests apply when interpreting that
  coordinate as a physical frequency. [Paper III, §2](https://arxiv.org/pdf/astro-ph/0507293)
- **Compound transforms.** The Harness
  `test_wcs_spectral_supported_compound_matrix_matches_astropy` checks the
  four sampling letters `F/W/A/V` against `FREQ-*2F`, `WAVE-*2W`,
  `AWAV-*2A`, and `VELO-*2V`, including the four identity aliases. The
  forward tolerances are `rtol=1e-11, atol=1e-7` in the returned units and
  the inverse tolerances are `rtol=1e-10, atol=2e-6 px`. Core self-round-trip
  coverage at `atol=1e-8 px, rtol=0` also includes the existing compatibility
  spellings `FREQ-Z2F`, `FREQ-B2F`, `FREQ-N2F`, `FREQ-E2F`, `ENER-F2E`,
  and `WAVN-F2N`. Those suffix letters extend the Paper III sampling
  alphabet. Harness `test_paper3_named_algorithm_chains_match_astropy` also
  checks the `FREQ-W2F`, `WAVE-F2W`, `AWAV-F2A`, linear `ENER`, linear
  `WAVN`, linear `VOPT`, and `WAVE-V2W` forward cases at `rtol=5e-9,
  atol=1e-18` in comparator units. Stage 05's
  `test_wcs_remaining_compound_type_chains_match_wcslib` covers all 18
  nonidentity chains for the six remaining output types. `ENER`, `WAVN`,
  and `VRAD` use the `F` associated variable and `W/A/V` sampling. `VOPT`
  and `ZOPT` use the `W` associated variable and `F/A/V` sampling. `BETA`
  uses the `V` associated variable and `F/W/A` sampling. The gates are
  `rtol=1e-10, atol=2e-9*abs(CDELT)` in world units and `rtol=0,
  atol=2e-7 px` for the inverse. The fixtures cover named test points and
  units. A sweep over rest inputs, singular domains, and calibration grids
  remains separate.
  [Paper III, §3.4 and Tables 2 and 5](https://arxiv.org/pdf/astro-ph/0507293)
- **Logarithmic.** Harness `test_wcs_spectral_log_axis_matches_astropy`
  checks `FREQ-LOG`, `WAVE-LOG`, and `WAVN-LOG` at
  `rtol=1e-12, atol=1e-12` in world values and `atol=1e-9 px` with
  NumPy's default relative tolerance for the inverse. Core
  `tests/test_spectral.py::test_spectral_axis_from_header_reads_wave_log_with_cd_matrix`
  matches a MaNGA-shaped synthetic Å axis against both the analytic
  exponential (`rtol=1e-13`) and WCSLIB (`rtol=1e-12`). Core checks actual
  half-pixel boundaries on an alternate `WAVE-LOG` solution. FITS-reader
  coverage for survey-specific `DC-FLAG`, `COEFF0`, and `COEFF1` base-ten
  conventions remains open. [Paper III, §3.2](https://arxiv.org/pdf/astro-ph/0507293)
- **Ideal grisms.** Harness `test_wcs_spectral_grism_axes_match_astropy`
  checks `WAVE`, `AWAV`, and `FREQ` with both `-GRI` and `-GRA`. The
  world gate uses `rtol=5e-9, atol=1e-20` in the returned units and the inverse
  gate uses `rtol=1e-12, atol=5e-6 px`. The `FREQ-GRA` case also
  requires relative error below `1e-11`. Core
  `test_nonlinear_wcs_alternate_grism_and_edges_match_wcslib` covers
  `AWAV-GRA` and `WAVE-GRI` with default `PV1_3` and half-pixel edges at
  `rtol=3e-12, atol=0`, alongside `WAVE-LOG` and `WAVE-F2W`. Multi-order
  slitless trace geometry and instrument-specific dispersion polynomials have
  separate calibration models. [Paper III, §5](https://arxiv.org/pdf/astro-ph/0507293)
- **Full type coverage for log and ideal grism.** The Stage 06 WCSLIB
  `test_wcs_spectral_log_and_grism_associated_types` supplements the primary
  cases above with all eight additional types. It checks four fractional
  and integer pixels at `rtol=5e-9, atol=2e-8*abs(CDELT)` in world units
  and `atol=5e-6 px` for the inverse.

## Header encodings, frames, and coupling

- **AIPS.** Core `test_aips_spectral_translation_matches_wcslib` checks
  `VELO-LSR` with `VELREF=257` and `0`, `FREQ-HEL` with an overriding
  `VELREF=3`, and `FELO-HEL` to `VOPT-F2W`. It checks translated CTYPE
  and spectral frame exactly and WCSLIB values at `rtol=1e-11, atol=2e-7`
  in world units. Additional `VELREF` codes and unvalidated older conventions
  remain outside this comparator set.
  [WCSLIB spcaips implementation](https://raw.githubusercontent.com/astropy/astropy/main/cextern/wcslib/C/spc.c)
- **Frames.** Core checks that `SPECSYS` is retained without changing the
  pixel-to-world coordinates. `test_spectral_frame_fits_and_vector_corrections`
  checks the Paper III Table 15 `VELOSYS` correction at its reference
  sightline within `1 Hz`, a `ZSOURCE` and `SSYSSRC` round trip, and an
  analytic transverse-velocity boost with an explicit ICRS direction and
  barycentric velocity provider. The WCS recognizes or carries the FITS
  labels `TOPOCENT`, `GEOCENTR`, `BARYCENT`, `HELIOCEN`, `LSRK`, `LSRD`,
  `GALACTOC`, `LOCALGRP`, `CMBDIPOL`, and `SOURCE`. For velocity vectors,
  the caller supplies an ephemeris, terrestrial site, and EOP as appropriate.
  Core `tests/test_redshift.py` independently
  compares the Earth barycentric velocity and sightline sign with Astropy
  at three dates (direction cosine >0.999, vector error <1 km/s,
  LOS beta `rtol=0.04, atol=2e-7`). Precision observatory radial velocities
  and transforms across all ten frames require separate gates.
  [Paper III, §7 and Tables 12 and 15](https://arxiv.org/pdf/astro-ph/0507293)
- **Binary-table and pixel-list headers.** Core
  `test_spectral_wcs_from_vector_table_alternate_header` tests the vector
  column's `TDIM`, alternate `WAVE-LOG`, and column-specific rest and frame
  metadata against the analytic exponential.
  `test_spectral_wcs_from_explicit_pixel_list_columns` checks selected
  columns and off-diagonal `TPn_k` with analytic forward and inverse values.
  `test_spectral_wcs_from_table_vector_with_row_coordinate_cells` checks a
  supplied same-row wavelength cell. These comparisons use float64
  `torch.testing.assert_close` defaults. The Greenbank follow-up uses the
  explicit `tables` mapping for row values and accepts WCS fields declared
  by matching `TTYPEn` names. `test_vector_table_wcs_greenbank_scalar_and_array_cells`
  compares the row-specific reference pixel and all seven ideal grism
  parameters against an equivalent image WCS with exact equality.
  `test_vector_table_wcs_cross_reference_uses_alternate_target_and_selected_row`
  checks exact `WAVE-TAB` and `FREQ` values from different alternate target
  columns chosen by case-sensitive `WCST`/`WCSX` tokens in two rows. The
  negative fixtures require rejection of missing and ambiguous cells and
  targets, cycles, mixed declarations, and incompatible shapes. The tests
  passed in Stage 06.
  Broad real-file coverage for vector-image and pixel-list encodings remains
  open.
  [Paper I, §§3.1–3.5 and Table 2](https://arxiv.org/pdf/astro-ph/0207407) · [Paper III, §8 and Table 13](https://arxiv.org/pdf/astro-ph/0507293)
- **Space, time, and Stokes.** Harness
  `test_wcs_spatial_plus_spectral_3d_matches_astropy` and
  `test_spatial_cube_coupled_cd_roundtrip_matches_astropy` cover TAN + spectra
  with both FITS origins and coupled CD (coupled world `rtol=1e-10, atol=1e-8`
  in axis units, inverse `rtol=1e-10, atol=1e-6 px`). Core
  `tests/test_wcs_axis_permutations.py::test_permuted_reversed_4d_pc_cd_matches_wcslib`
  covers permuted TAN, TIME, and FREQ with both PC and CD, an exact axis-correlation
  pattern, and a `2e-8 px` absolute inverse gate. The coupled spectral/time
  tabular test in that file gates a `3e-8 px` round trip. Core
  `tests/test_wcs_api.py::test_wcs_mixed_pixel_world_solves_spatial_cube_coupled_extra_axes`
  also checks mixed spatial/spectral/time linear constraints. Core
  `tests/test_spectral_workflows.py::test_stokes_radio_fits_and_beam_temperature`
  checks FITS I/Q plane identity, a descending frequency axis, beam conversion,
  and per-Stokes extraction. Unchecked cases include all remaining correlation
  codes, nonlinear or coupled Stokes, and arbitrary spacetime-dependent spectral
  frame corrections. A coupled spectral WCS requires the full coordinate
  transform when there is no single spectrum axis shared by all sightlines.
  [Paper II](https://arxiv.org/abs/astro-ph/0207413) · [FITS time coordinates](https://arxiv.org/abs/1409.7583) · [FITS Standard](https://fits.gsfc.nasa.gov/fits_standard.html)

## FITS lookup forms and evidence

The index vector defaults to `1..K`. A named index column replaces that vector.
The FITS rules allow half of the first and last index intervals for
extrapolation. In a packed cell, `TDIM=(M,K1,...,KM)` stores the coordinate
components along the fastest axis and `PVi_3` identifies the component and its
index dimension. `PSi_0`, `PVi_1`, `PVi_2`, `PSi_1`, and `PSi_2` select
the extension, version, level, coordinate column, and optional index column.
[Paper III, §6.1 and Table 7](https://arxiv.org/pdf/astro-ph/0507293)

- **Separable.** Core `tests/test_wcs_tabular.py` tests ascending and descending
  vectors, named and implicit indices, separate multidimensional columns with
  a separable coordinate, alternate headers, default and explicit extension
  version/level, ambiguous column names, and missing data.
  `test_fits_tabular_discontinuities_and_half_index_extrapolation` checks the
  analytic values and NaN mask both ways across a repeated index.
  `test_cube_writer_preserves_exact_spectral_edges_and_metadata` checks standard
  one-row `TDIM=(1,7)`, an explicit index column interleaving centers and
  boundaries, and metadata round-trip.
  `test_original_torchsky_scalar_table_remains_readable` checks the historical
  multirow scalar-coordinate encoding and its edge reconstruction.
- **Coupled.** Core tests cover legacy separate component arrays, a shared
  packed cell with a nonsquare grid, analytic multilinear forward values and
  Jacobians, descending index axes, single-knot dimensions, and both a folded
  (ambiguous) and an overdetermined (off-manifold) inverse.
  `test_spherex_style_alternate_packed_fits_lookup` gates an injective synthetic
  detector inverse at `1e-8 px` with separate and stacked forward inputs. Its
  `PSi_3` compatibility spelling is distinct from the standard `PVi_3` cards
  in the real QR3 archive file.
  `test_fits_packed_three_pixel_four_world_axes` gates a virtual fourth
  world axis at `1e-8 px` and checks the `4×3` forward Jacobian shape.
  Stage 04's `test_fits_coupled_packed_lookup_repeated_index_forward_and_inverse`
  checks both sides and the undefined location of a jump at `1e-8 px` inverse
  tolerance. `test_wcs_independent_coupled_fits_lookup_groups_share_extension`
  checks two packed cells in one extension, with off-diagonal PC coupling
  between their intermediate inputs, at the same inverse tolerance.
- **Inverse meaning.** A folded table can map several pixels to the same
  world vector. The checked 2D case returns NaN for distinct solutions and
  deduplicates a root on a continuous cell boundary. An overdetermined
  lookup can reject off-manifold input. The generic high-rank solver has
  nearest-seed coverage. Full enumeration and uniqueness certification for
  higher-rank or arbitrarily folded multilinear grids remain unchecked.
  Complete pixel/world transforms support separate coupled groups. Mixed
  batches may contain complete rows even with cross-group PC/CD dependence.
  Partial rows support physically independent groups with adequate constraints.
  A partial lookup within one group requires a signed, scaled, or permuted
  one-to-one pixel/index mapping. The solver checks residuals and local
  Jacobian rank. Dense partial affine coupling and global uniqueness across
  arbitrary groups require additional inverse machinery.
- **Real SPHEREx alternate W.** The IRSA QR3 detector-1 cutout contains a
  `WCS-WAVE` table with one `VALUES` cell and `TDIM=(2,9,9)`. Three cutout
  positions, `(0,0)`, `(7,7)`, and `(14,14)`, matched an independent
  bilinear calculation to `2e-16 µm` absolute. Independently solving the
  original detector cells gave four numerical root candidates per checked
  world pair, consistent with the ambiguous inverse. This visualization table is an
  approximate detector calibration. Science extraction uses the matching
  `CWAVE` and `CBAND` images. The archived cutout identity and replay command
  are in the campaign page.
  [QR3 canary and replay](spectroscopy-validation.md#spherex-archive-canary) · [IRSA product description](https://caltech-ipac.github.io/spherex-archive-documentation/spherex-data-products/)
- **Published SPHEREx DR1 cube.** Stage 05's Harness
  `tests/test_spectroscopy_archive.py::test_spherex_dr1_hips_cube_matches_published_wcs_table`
  passed on IRSA HiPS tile 445. The published file's `IMAGE` WCS has one
  spectral coordinate, which the gate checks for all 102 channels against
  `WCS-WAVE` and `SPECTRAL_CHANNELS.WAVELENGTH`. `BANDWIDTH` is a separate
  positive-valued `SPECTRAL_CHANNELS` column. The gate also checks three
  pixel axes and `NHITS`/`FLAGS` handling and uses float64
  `torch.testing.assert_close` for world values. The synthetic
  three-pixel/four-world-axis fixture covers the separate representative
  layout described in the supplement.
  [Published tile](https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/hips5_cube/hips_20261026/Norder5/Dir0/Npix445_cube.fits) · [SPHEREx Explanatory Supplement, §3.4.8](https://irsa.ipac.caltech.edu/data/SPHEREx/docs/SPHEREx_Expsupp.pdf)
- **Published ALMA cube.** The Stage 03 M33 CO(2–1) archive gate compared
  matched radio channel bins through TorchSky and Astropy/SpectralCube.
  It requires at least 100 finite pixels for integrated intensity
  (`rtol=3e-7, atol=2e-4` in native integrated units) and at least 10
  above-threshold pixels for the centroid (`rtol=5e-8, atol=2e-3` in the
  native spectral unit). This checks physical bin sampling and cube metadata
  through the science workflow. [Published ALMA cutout](https://zenodo.org/records/4021108)

The QR3 forward comparison can be replayed on CANFAR with the installed
Harness subject and the cutout from the canary link above. The independent
interpolator uses the FITS storage order of the raw table cell.

```python
import numpy as np
import torch
import torchfits
from scipy.interpolate import RegularGridInterpolator

from torchsky.wcs import WCS

pixels = np.array([[0., 0.], [7., 7.], [14., 14.]])
with torchfits.open("/tmp/spherex-qr3-cutout.fits") as hdul:
    cards = dict(hdul["IMAGE"].header)
    table = hdul["WCS-WAVE"]
    x, y = (np.asarray(table[name]).reshape(-1) for name in ("X", "Y"))
    values = np.asarray(table["VALUES"], dtype=np.float64).reshape(y.size, x.size, 2)
    refpix = np.array([cards[f"CRPIX{i}W"] for i in (1, 2)])
    scale = np.array([cards[f"CDELT{i}W"] for i in (1, 2)])
    refval = np.array([cards[f"CRVAL{i}W"] for i in (1, 2)])
    pc = np.array([[cards.get(f"PC{i}_{j}W", int(i == j)) for j in (1, 2)] for i in (1, 2)])
    index_xy = refval + scale * ((pixels + 1 - refpix) @ pc.T)
    expected = RegularGridInterpolator((y, x), values)(index_xy[:, ::-1])
    got = WCS(cards, key="W", tables=hdul).pixel_to_world(torch.from_numpy(pixels))
np.testing.assert_allclose(got.numpy(), expected, atol=1e-15, rtol=0)
```

## Design assessment

For partial mixed constraints, eliminate the known pixel coordinates first and
evaluate the requested world components as residuals of the forward WCS.
A graph from the nonzero PC/CD entries and the lookup group dependencies gives
independent constrained components only when the corresponding unknown pixel
sets separate. Two packed columns can still depend on the same physical pixel
through the linear transform. A solver can use direct inversion for a whole
known group, use the existing multilinear derivatives on a candidate cell, and
check the combined residual in each axis's units. Repeat-index surfaces and
cell boundaries delimit the search, and discrete Stokes coordinates need
discrete treatment. Return an explicit underdetermined, off-manifold, or
ambiguous result unless the domain and rank support a unique solution. A
scalable first extension is block-separable constraints with bounded candidate
cells, before addressing arbitrary cross-group PC/CD coupling. WCSLIB
`wcsmix` solves a much narrower case involving one celestial coordinate, so
it is an oracle for that special case only.
[Paper I, linear transform](https://arxiv.org/pdf/astro-ph/0207407) · [Paper III, §6](https://arxiv.org/pdf/astro-ph/0507293) · [WCSLIB wcsmix documentation](https://lweb.cfa.harvard.edu/sma/miriad/wbcorrTest/downLoad/NewFormat/miriad-sma3.1.2/doc/wcslib.pdf)

Further gaps follow from the current implementation:

1. Rectangular WCS and coupled-grid subsetting need dedicated tests and handling.
   `WCS._normalize_wcs_slice` currently uses world dimensionality and
   `_slice_preserve_axes` indexes physical image shape per WCS axis.
   `_sub_wcs` currently passes only the 1D tabular axes when rebuilding the
   retained transform. A 3-pixel, 4-world-axis cube needs distinct cutout
   tests that preserve the virtual axis and its lookup. Whole-group preservation
   is tractable by remapping axis identities. Dropping one physical axis inside
   a coupled group requires either a restricted lookup on the fixed slice or
   an explicit rejection. [Paper I, §2.2](https://arxiv.org/pdf/astro-ph/0207407)
2. Higher-rank coupled table inverses require broader root and domain
   certification than the current nearest-seed solver. An exhaustive oracle
   on small synthetic tables could first distinguish a unique root, erased
   information, and several valid roots across cells. [Paper III, §6.1.2](https://arxiv.org/pdf/astro-ph/0507293)
