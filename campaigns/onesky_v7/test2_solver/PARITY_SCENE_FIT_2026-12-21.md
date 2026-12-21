# scene_fit against the Stage One solver (21 Dec 2026)

Script: `parity_scene_fit.py`. Subject: `torchsky.experimental.scene_fit` at torchsky commit d090b4a (PR 10), against `stage1_solver.py`
in this folder. Same pixels, same PSF modes, same pixel convention; the two renderers agree to 3e-14 on one source.

The first run (at d185345) found two defects in scene_fit, both fixed in d090b4a:

1. `prune` stopped with a singular linear solve when a neighbour block held an atom that no pixel sees or two atoms at one place
   (36-source field, round 1).
2. Slides left point sources with widths of a few mas, which the likelihood cannot shrink to zero. On the 100-source field the final
   chi-square was 16,281 against the lab's 15,163 and the flux scatter was twice the lab's; making those 29 atoms points with refitted
   fluxes brought it to 15,203. Fix: `collapse()`, an extended atom becomes a point unless its shape earns k_sigma^2 in likelihood.

After the fixes (CPU, 4 threads):

| Field | Solver | Rounds, stop | Found / spurious | Position rms (mas) | Flux ratio median, rms | Final chi-square | Time |
|---|---|---|---|---|---|---|---|
| Pure noise, 3 x 48^2 | lab | 1, criterion | 0 | | | 7063.3 | 0.1 s |
| | scene_fit | 1, criterion | 0 | | | 7063.3 | 0.1 s |
| 36 sources, 3 x 64^2 | lab | 2, criterion | 36 / 0 | 0.343 | 1.0008, 0.0077 | 12205.7 | 0.8 s |
| | scene_fit | 2, criterion | 36 / 0 | 0.342 | 1.0008, 0.0077 | 12205.9 | 10.2 s |
| 64 sources, 3 x 64^2 | lab | 2, criterion | 64 / 0 | 0.322 | 1.0011, 0.0084 | 12292.0 | 0.6 s |
| | scene_fit | 3, criterion | 64 / 0 | 0.315 | 1.0012, 0.0084 | 12293.3 | 17.7 s |
| 100 faint sources, 3 x 72^2 | lab | 2, criterion | 100 / 0 | 0.356 | 1.0003, 0.0101 | 15163.3 | 0.6 s |
| | scene_fit | 4, criterion | 100 / 0 | 0.356 | 1.0003, 0.0101 | 15163.2 | 47.1 s |

Reading: on these fields scene_fit reproduces the lab solver's answer. It is 10 to 80 times slower on small CPU fields; speed is a
promotion item for the harness, not a correctness one. Not covered here: learned kernels, motions, several bands, real exposures.
