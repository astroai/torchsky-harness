# One Sky v7 working notes

The notes, check scripts, launchers and results written while the
formulation was revised and the v7 tests ran (22 to 30 November 2026). They
were kept untracked in the
author's torchsky checkout under `notes/onesky_latent_sky/` and were copied
here unchanged on 21 December 2026 as `latent_sky/`.

| Path | What it is |
|---|---|
| [`latent_sky/START_HERE.md`](latent_sky/START_HERE.md), [`latent_sky/HANDOFF.md`](latent_sky/HANDOFF.md), [`latent_sky/TASKS.md`](latent_sky/TASKS.md) | Where the work stood, and what was next, at the last handoff. The `_before_audit` files are earlier versions of the start page and task list. |
| [`latent_sky/FREEZE_SPEC_V7.md`](latent_sky/FREEZE_SPEC_V7.md) | The frozen engineering specification for version 7, tasks 2 to 4 (27 November). |
| [`latent_sky/SMACS_MULTI_SPACE_PLAN.md`](latent_sky/SMACS_MULTI_SPACE_PLAN.md) | The benchmark plan for SMACS 0723 across all wavelengths and instruments. |
| `latent_sky/check_*.py` | Small numerical checks of the formulation's forms and of the answers to each review. |
| `latent_sky/launch_*.sh`, `latent_sky/work/canfar/` | CANFAR launchers and their environments. |
| `latent_sky/work/check0/` | Checks 0a to 0c of section 11.1 (27 November), with the page that shows them. |
| `latent_sky/work/test1_f6/`, `latent_sky/work/test2_v1/` | Results of test 1 on an H100 and of the first test 2 runs (pure noise, LMC, SMACS). |
| `latent_sky/work/s2_results/` | The protocol v2 bridge to the field operator fits, the SPHEREx and depth-preservation results, and the births decision of 30 November. |
| `latent_sky/work/smacs_11mission/` | SMACS 0723 across ten missions, X-ray to millimetre. |
| `latent_sky/work/summary/` | Seeds, pulls and residual diagnostics, with the scripts that built them. |
| `latent_sky/work/protocol_v2/`, `latent_sky/work/s2_audit/` | Header audits and the inventories behind protocol v2. |

The scripts are frozen as they were run. They import from the lab's layout
and the author's paths, so most do not run from here without changes.

## Files left out of Git

[`EXTERNAL_FILES.tsv`](EXTERNAL_FILES.tsv) lists 80 files (0.95 GB) that are
not in Git, with their size and SHA-256: archive sample exposures (FITS),
rendered model images and pixel tables (`.npz`), two HTML pages over 2 MB and
two JSON files over 2 MB (the LMC headers and the SMACS union splits). On
21 December 2026 they were only on the author's machine, under the path in the
`mac_path` column, relative to `~/src/astroai/torchsky/`. The FITS samples can
be fetched again from their archives; the rest are derived products.
