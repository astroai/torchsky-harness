"""Diversity gate: a joint fit must predict each instrument's held-out pixels no worse than that instrument's fit alone.

Inputs are the paired score tables that score_common.py (JWST, protocol mask) and score_cross.py (HST, side files) write with --out,
each run with the instrument's ALONE fit as --reference and the joint fits as --runs, and optionally the runs' fit.log files, which
say how much optimisation each instrument got inside the joint fit.

    python gate.py --score jwst=scores/gate_jwst.json --score hst=scores/gate_hst.json \
        --log jwst=RUNS/lib_d400_ea33308/fit.log --log hst=RUNS/x_hst_d400_ea33308/fit.log \
        --log joint=RUNS/x_jd400_ea33308/fit.log --log joint_groups=RUNS/x_jdg400_ea33308/fit.log --out scores/gate.json

Verdict per instrument, brightness class and joint run, from the paired difference d = joint - alone (chi2/N) and its 68% bootstrap
interval [lo, hi] over dither groups, as the score scripts report it:
    worse   lo > 0   (the joint fit is worse; about 84% one-sided)
    better  hi < 0
    level   otherwise, or no interval (fewer than three groups)
A joint run passes the gate when no instrument is 'worse' in the headline class (signal-to-noise 5 and above).

Optimisation share: patches are drawn uniformly from one pool of every training patch (plus the bright-patch importance draws), so an
instrument gets about steps x (its patches / all patches) draws in a joint fit. The patch count of an instrument is the count its own
alone fit logs (same split, same patch size). Reported as draws relative to its alone fit; patches per step must be equal in the runs
(they cancel). Below 1, part of a joint run's deficit can be optimisation, not model.
"""

import argparse
import json
import re

HEADLINE = "headline >=5"
FIT_RE = re.compile(r"fit: (\d+) training exposures, (\d+) patches")
DONE_RE = re.compile(r"fit done(?: in [\d.]+ min)?: (\d+) steps")


def verdict(d):
    lo, hi = d.get("lo"), d.get("hi")
    if lo is not None and lo > 0:
        return "worse"
    if hi is not None and hi < 0:
        return "better"
    return "level"


def read_log(path):
    """(training patches, steps) from a fit.log: the first 'fit:' line and the last 'fit done' line."""
    patches = steps = None
    with open(path) as f:
        for line in f:
            m = FIT_RE.search(line)
            if m and patches is None:
                patches = int(m.group(2))
            m = DONE_RE.search(line)
            if m:
                steps = int(m.group(1))
    return patches, steps


def gate(scores, logs=None):
    """scores: {instrument: score JSON}; logs: {label: (patches, steps)} with one label per instrument (its alone fit) and one per
    joint run. Returns {"classes": rows, "share": rows, "pass": {run: bool}}."""
    rows, passed, seen = [], {}, set()
    for inst, s in scores.items():
        ref = s["reference"]
        for cls, rec in s["all"].items():
            for key, d in rec.items():
                if not key.endswith(f"-{ref}"):
                    continue
                run = key[: -len(ref) - 1]
                v = verdict(d)
                rows.append({"instrument": inst, "class": cls, "run": run, "alone": rec[ref]["value"], "joint": rec[run]["value"],
                             "diff": d["value"], "lo": d.get("lo"), "hi": d.get("hi"), "n": rec.get("n"), "verdict": v})
                seen.add((run, inst))
                if cls == HEADLINE:
                    passed[run] = passed.get(run, True) and v != "worse"
    share = []
    if logs:
        insts = [k for k in scores if k in logs]
        for run in passed:
            if run not in logs:
                continue
            pj, sj = logs[run]
            for inst in insts:
                if (run, inst) not in seen:  # a run that does not predict this instrument (e.g. a second fit of one instrument)
                    continue
                pa, sa = logs[inst]
                if None in (pj, sj, pa, sa) or not pj or not sa:
                    continue
                share.append({"run": run, "instrument": inst, "patch_fraction": pa / pj, "draws_vs_alone": sj * (pa / pj) / sa})
    return {"classes": rows, "share": share, "pass": passed}


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="append", required=True, help="instrument=score JSON (reference = that instrument alone)")
    ap.add_argument("--log", action="append", default=[], help="label=fit.log; the label is an instrument (alone fit) or a joint run")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    scores = {}
    for tok in a.score:
        k, p = tok.split("=", 1)
        scores[k] = json.load(open(p))
    logs = {}
    for tok in a.log:
        k, p = tok.split("=", 1)
        logs[k] = read_log(p)
    g = gate(scores, logs)
    print("| Instrument | Class | Run | Alone | Run | Run minus alone [68%] | Verdict |")
    print("|---|---|---|---|---|---|---|")
    for r in g["classes"]:
        print(f"| {r['instrument']} | {r['class']} | {r['run']} | {fmt(r['alone'])} | {fmt(r['joint'])} | "
              f"{r['diff']:+.3f} [{fmt(r['lo'], 2)}, {fmt(r['hi'], 2)}] | {r['verdict']} |")
    if g["share"]:
        print("\n| Run | Instrument | Share of patches | Draws relative to alone |")
        print("|---|---|---|---|")
        for r in g["share"]:
            print(f"| {r['run']} | {r['instrument']} | {r['patch_fraction']:.2f} | {r['draws_vs_alone']:.2f} |")
    print("\nGate (headline, no instrument worse than alone): " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in g["pass"].items()))
    if a.out:
        json.dump(g, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
