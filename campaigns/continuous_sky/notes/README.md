# Field operator track: working notes

Notes and scripts of the field operator track that were kept untracked in the
author's torchsky checkout (`~/src/astroai/torchsky/notes/`). They were copied
here unchanged on 21 December 2026.

| Path | What it is |
|---|---|
| [`exposure_fit_solver_port/REPORT_2026-11-22.md`](exposure_fit_solver_port/REPORT_2026-11-22.md) | Report on the solver port into `torchsky.map.exposure_fit` (22 November), with its truth checks and figures in `checks/`. |
| `onesky_v3_step1/` | Accuracy and cost of step 1 of the `onesky_v3` runs (22 November). |
| `one_sky_every_scale/` | `mrfield.py` (a multiresolution Gaussian frame in position and wavelength with exact instrument operators) and `sim.py` (22 November). |
| [`precursors/formulation_map.tex`](precursors/formulation_map.tex), [`precursors/formulation_map.pdf`](precursors/formulation_map.pdf) | Deep field reconstruction via continuous spatial-spectral fields: the formulation of the September 2026 SMACS experiment, the earliest in this line. |
| [`precursors/field_response_discovery_plan.md`](precursors/field_response_discovery_plan.md) | The plan of 12 October 2026 for calibrated fields, instrument response and discovery, with its [status](precursors/field_response_discovery_status.md) and [amendments](precursors/field_response_discovery_amendments.md). The field operator formulation in `../docs/` grew from it. |
| [`precursors/inr_foam_problem_formulation.md`](precursors/inr_foam_problem_formulation.md), `precursors/learned_optimizer.py` | The INR and power foam formulation of the sky, and a learned optimizer prototype for a factorized scene (October). |

The scripts are frozen as they were run and may need the author's paths.

## Files left out of Git

[`EXTERNAL_FILES.tsv`](EXTERNAL_FILES.tsv) lists 7 saved torch states of the
solver port's truth checks (3.2 MB), with size and SHA-256. On 21 December
2026 they were only on the author's machine, under the `mac_path` column,
relative to `~/src/astroai/torchsky/`.
