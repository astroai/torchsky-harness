# One Sky v7 campaign: one sky through many instruments

The One Sky v7 experiments, moved here from the private `torchsky-lab`
repository (branch `claude/project-thread-9mv7u9` at `a07a204`, lab PR #20,
which includes tracks A and B from lab PRs #13 and #15). The git history is
kept, with paths rewritten from `experiments/onesky_v7/` to
`campaigns/onesky_v7/`. The self-supervised track (`ssl_track`) stays in the
lab.

The campaign is frozen. The reusable parts (the free-form renderer, the shared
sky solver and response calibration, measurement records, learned rest-frame
spectra, the SPHEREx operator, and the count, visibility and polarization
operators) are being rebuilt as `torchsky.experimental` modules with tests.
New One Sky work starts there, and the scripts here become thin drivers.

## Where to start

- [`formulation/onesky.md`](formulation/onesky.md): the formulation the tests
  answer to (version 7), with its order of work in section 11.1. Earlier
  versions are in `formulation/history/`.
- [`notes/`](notes/README.md): the handoff, task list, checks and results
  written while the tests ran, including the SMACS 0723 multi-instrument plan.
- [`ROADMAP_AND_HANDOFF.md`](ROADMAP_AND_HANDOFF.md): status, results by test
  and track, and the open items (section 6.3 and later).
- [`TORCHSKY_MERGE_ROADMAP.md`](TORCHSKY_MERGE_ROADMAP.md): the forward and
  fitting contract, and the plan for moving primitives into torchsky.
- `protocol_v2/`: the held-out splits every test scores against.
- `test1_f6/` to `test7_multi_instrument/`, `stage_s1_bridge/` to
  `stage_s3_multiphysics/`: one directory per test or stage, each with its
  scripts, CANFAR launchers and bounded tests.

## Running the bounded tests

Install the subject first, as for every harness evaluation, then run the tests
of one directory at a time:

```sh
pixi run -e test install-subject ../torchsky
OMP_NUM_THREADS=2 pixi run -e test -- pytest -q campaigns/onesky_v7/test1_f6
```

The default `pixi run test` does not collect these tests. Some read local data
or need a GPU and skip without them. Paths under `/Users/fabbros` in the
handoff notes and launchers are the original author's machine.
