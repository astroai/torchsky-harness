"""Print the score tables of the nine 12-hour fits (os4_*) as Markdown, from the files written by score_os4.sh.
python os4_tables.py <scratch>/summary
One metric per table: reduced chi-square chi2/N with the pipeline error, 68% interval from a bootstrap over dither groups.
"""
import json
import sys

OUT = sys.argv[1]
CLS0 = ["<1", "1-5", "5-20", "20-50", "50-200", ">200"]
HEAD = "headline >=5"


def f(v):
    return "–" if v is None else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")


def table(name, title, methods):
    d = json.load(open(f"{OUT}/{name}.json"))
    ref = d["reference"]
    A = d["all"]
    CLS = [c for c in CLS0 if c in A]
    print(f"\n### {title}\nreference `{ref}`; headline pixels {A[HEAD]['n']:,}; exposures {len(d.get('exposures', [])) or ''}\n")
    print("| Fit | headline χ²/N | difference from reference | " + " | ".join(f"{c} ({A[c]['n']:,})" for c in CLS) + " |")
    print("|---|---|---|" + "---|" * len(CLS))
    for m in methods:
        if m not in A[HEAD]:
            continue
        h = A[HEAD][m]
        dd = A[HEAD].get(f"{m}-{ref}")
        ds = "reference" if dd is None else f"{dd['value']:+.3f} [{dd['lo']:+.3f}, {dd['hi']:+.3f}]"
        print(f"| {m} | {h['value']:.3f} [{f(h['lo'])}, {f(h['hi'])}] | {ds} | " + " | ".join(f(A[c][m]["value"]) for c in CLS) + " |")
    print("\nPaired differences from the reference per class (method − reference, 68% interval):\n")
    print("| Fit | " + " | ".join(CLS) + " |")
    print("|---|" + "---|" * len(CLS))
    for m in methods:
        if f"{m}-{ref}" not in A[HEAD]:
            continue
        print(f"| {m} | " + " | ".join(f"{A[c][f'{m}-{ref}']['value']:+.3g} [{A[c][f'{m}-{ref}']['lo']:+.3g}, {A[c][f'{m}-{ref}']['hi']:+.3g}]" for c in CLS) + " |")
    if d.get("bands"):
        bands = list(d["bands"])
        print("\nHeadline χ²/N per filter:\n")
        print("| Fit | " + " | ".join(bands) + " |")
        print("|---|" + "---|" * len(bands))
        for m in methods:
            row = []
            for b in bands:
                x = d["bands"][b]
                x = x.get(HEAD, x) if isinstance(x, dict) else x
                row.append(f(x[m]["value"]) if m in x else "–")
            if any(r != "–" for r in row):
                print(f"| {m} | " + " | ".join(row) + " |")


SM = ["ctrl", "state", "lat", "lat11", "lat_state", "full"]
table("os4_smacs_jwst", "SMACS, 24 held-out JWST exposures", ["pipeline", "jwst_alone_200", "jwst_alone_400", "joint_200"] + SM)
table("os4_smacs_jwst_vs_alone", "SMACS, 24 held-out JWST exposures, against JWST alone at 400 minutes", ["jwst_alone_400", "joint_200"] + SM)
table("os4_smacs_hst", "SMACS, 15 held-out HST WFC3/IR exposures", ["hst_alone_200", "joint_200"] + SM)
table("os4_smacs_hst_vs_alone", "SMACS, 15 held-out HST exposures, against HST alone at 200 minutes", ["hst_alone_200", "joint_200"] + SM)
table("os4_lmc", "LMC, 20 held-out exposures", ["pipeline", "ctrl_200", "ctrl", "lat_state", "full"])
