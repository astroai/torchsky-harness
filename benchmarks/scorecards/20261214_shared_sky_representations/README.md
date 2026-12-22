# Shared sky from adaptive Gaussian atoms and a neural field

## Formulation

One nonnegative, static surface-brightness field $S(x,y)$ on a 9 × 9 arcsec tangent-plane patch generates all native observations. For visit $e$ and retained detector pixel $p$,

$$
m_{ep} = b_e + t_e \int_\Omega K_{ep}(W_e u)\,S(u)\,d^2u .
$$

Here $W_e$ is the known sky-to-detector transformation, $K_{ep}$ is the known core-and-wing PSF integrated over that native pixel, and $t_e$ is the throughput. $S$ has units of incident flux per square arcsec. The comparison calls Torchsky's pixel-integrated Gaussian response for each term of the PSF mixture. Midpoint quadrature integrates incident flux in sky coordinates and multiplies by the quadrature cell area once. Observations stay on their native pixel grids.

Both arms minimize the sum of squared native-pixel residuals divided by the known pixel noise variance, plus a squared penalty on the difference between each visit pedestal and its independent blank measurement. The pedestal is eliminated analytically at each fit step. Four visits provide 642 unmasked training pixels in total. Two new visits, one from each camera, are held out. Their noisy predictions use the independent blanks directly.

- **Adaptive Gaussian atoms.** The field $S(u)=\sum_j f_j\,\mathcal N(u;c_j,\mathrm{diag}(s_j^2))$ starts empty. Each added atom has a nonnegative integrated flux $f_j$, two free coordinates $c_j$, and two free axis-aligned widths $s_j$. Positive weighted correlations of trial native-pixel footprints with the joint training residual select births. The predicted gain profiles out the pedestals while holding the current sky fixed. L-BFGS then refines all atoms jointly, with positions bounded to ±4 arcsec and widths to 0.16–1.9 arcsec. The first run allows nine accepted births and up to 42 optimizer iterations after each birth.
- **Neural field.** The field is $S(u)=60\,\mathrm{softplus}(g_\theta(\phi(u)))$, where $\phi$ contains normalized coordinates and fixed Fourier features, and $g_\theta$ is a two-layer width-24 tanh MLP with a scalar readout. The same parameters serve every visit. The budget is 440 full-batch Adam steps followed by up to 90 L-BFGS iterations. Each trial uses a recorded initialization seed.

Each arm sees identical masked pixels, noise draws, blank measurements, responses, and training quadrature. The fits infer the entire scene from those pixels. There are two truth morphologies with the same compact sources, including a close pair. One adds Gaussian extended emission and the other adds curved filamentary emission. The simulator uses NumPy and SciPy normal CDF differences on a finer sky grid. The first protocol fits at 60² nodes and scores held pixels at 96². After inspecting the first run, two sensitivity checks changed the quadrature (96² fit and 112² held) or the Gaussian cap (18 atoms). All protocols use 128² nodes to generate simulated observations and score the incident sky. Three realizations per truth morphology vary the noise and neural initialization. Each morphology and the visit geometry are fixed across those realizations. [First protocol](protocol.json) · [Finer-grid protocol](fine_grid_protocol.json) · [Atom-budget protocol](atom_budget_protocol.json)

## Results

Medians across the three realizations for the finer-grid comparison. The first three error columns are relative L2 against noise-free truth. The diffuse column gives the absolute fractional flux error in a fixed smooth aperture through the filament location.

| Truth | Fit | Held camera A | Held camera B | Incident sky | Diffuse flux | Median CPU fit time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian mixture | 9 Gaussian atoms | 3.89% | 2.35% | 34.1% | 1.55% | 1.54 s |
| Gaussian mixture | Neural field | 2.89% | 1.74% | 35.9% | 1.95% | 3.81 s |
| Curved filament | 9 Gaussian atoms | 4.87% | 2.92% | 27.2% | 4.61% | 1.51 s |
| Curved filament | Neural field | 2.82% | 1.52% | 38.5% | 1.75% | 3.83 s |

The neural field predicted both held cameras more accurately at the nine-atom budget, and measured filament-aperture flux more accurately. The atom model had lower incident brightness error in both morphologies. Compact-pair aperture flux errors were below 0.8% at the median in all four fine-grid comparisons, despite much larger differences in pixel-scale incident brightness. Native predictions, incident morphology, and aperture flux give different answers about recovery. [Finer-grid scores](fine_grid_scores.json)

At 60² fit nodes, raising the atom cap from 9 to 18 improved held predictions in both morphologies. It brought Gaussian-mixture camera A error to 2.64% versus 2.91% for the neural field and camera B to 2.11% versus 1.71%. For the filament, the 18 atoms reached 3.34% and 1.90% versus 2.85% and 1.58% for the neural field. The 18-atom and neural fits each took a median of about 1.6 CPU seconds, excluding a reusable Gaussian proposal bank that took about 0.1 seconds. The 9- and 18-atom fits have 45 and 90 parameters, respectively. The neural field has 1,177. All Gaussian fits reached their cap. [First scores](scores.json) · [Atom-budget scores](atom_budget_scores.json)

The independent simulation agreed with the Torchsky response applied to the known incident sky to within 0.00020 detector noise standard deviations per pixel on the 60² fit grid. Re-rendering learned neural fields on the finer held grid changed a pixel by up to 0.22 noise standard deviations in the first run and 0.017 with the finer fitting grid. The neural field's held-pixel advantage at the nine-atom budget persisted at the finer resolution.

This is a small, achromatic simulation with known calibration and diagonal noise, using dense response matrices. The repeated noise draws measure behavior for these two fixed morphologies. Real-data transfer, unknown calibration, uncertainty coverage, and survey-scale cost remain unmeasured.

## Reproduction

Install a non-editable Torchsky subject in the harness Pixi test environment.
Run the benchmark from the harness root with a fresh JSON output path.
Substitute the corresponding protocol to repeat either sensitivity check.

```sh
pixi run -e test -- python -m benchmarks.bench_shared_sky_representations \
  --protocol benchmarks/scorecards/20261214_shared_sky_representations/protocol.json \
  --json-out /tmp/shared-sky-scores.json
pixi run -e test -- pytest -q tests/test_shared_sky_representations.py
```

The results record the installed package fingerprint and import path.
The tests check the native operator against an analytic Gaussian convolution,
the fitted pedestal against augmented least squares, held-data exclusion,
the atom-birth objective gain, and both optimizers on synthetic data.
[Runner and protocol hashes](frozen.sha256)

