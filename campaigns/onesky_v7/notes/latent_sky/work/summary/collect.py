"""Fetch finished predictions, score everything on the common pixels, write the JSON files the report is built from.
    python collect.py            (run through pixi from the torchsky checkout)
"""
import json, os, subprocess, sys

S = "/private/tmp/claude-502/-Users-fabbros-src-astroai-torchsky/6d0d5800-ed99-4132-ac31-f3c3496330ea/scratchpad"
C, OUT = S + "/canfar", S + "/summary"
H = "/Users/fabbros/src/astroai/torchsky-harness/campaigns/continuous_sky/onesky_v3"
VCP = os.path.expanduser("~/cadcenv/bin/vcp")
ARC = "arc:projects/ots/adass2026"
ROOTS = [l.strip() for l in open(C + "/held_roots.txt") if l.strip()]

# key -> (local prediction folder, protocol method name on arc or None when only local)
METHODS = {
    "pipeline": ("pred_stage3_blot", None), "proto0": ("pred_onesky_minimal_seed0", None), "proto1": ("pred_onesky_minimal_seed1", None),
    "base0": ("pred_lib_base_s0", "lib_base_s0"), "base1": ("pred_lib_base_s1", "lib_base_s1"),
    "direct0": ("pred_lib_direct_s0", "lib_direct_s0"), "direct1": ("pred_lib_direct_s1", "lib_direct_s1"),
    "dfloor02": ("pred_lib_direct_floor02_s0", "lib_direct_floor02_s0"),
    "direct0_400": ("pred_lib_direct_s0_400m", "lib_direct_s0_400m"), "base0_400": ("pred_lib_base_s0_400m", "lib_base_s0_400m"),
    "ks_base0": ("pred_ks_base_s0", "ks_base_s0"), "ks_base1": ("pred_ks_base_s1", "ks_base_s1"),
    "ks_direct0": ("pred_ks_direct_s0", "ks_direct_s0"), "ks_direct1": ("pred_ks_direct_s1", "ks_direct_s1"), "ks_direct2": ("pred_ks_direct_s2", "ks_direct_s2"),
    "joint_direct_ks": ("pred_x_joint_direct_ks", "x_joint_direct_ks"),
    "ks_aff": ("pred_ks_direct_s0_aff", "ks_direct_s0_aff"), "ks_flat": ("pred_ks_direct_flatnoise", "ks_direct_flatnoise"), "ks_nofloor": ("pred_ks_direct_nofloor", "ks_direct_nofloor"),
    "ks_h0": ("pred_ks_direct_h0", "ks_direct_h0"), "ks_h1": ("pred_ks_direct_h1", "ks_direct_h1"), "joint_base_400": ("pred_x_joint_base_400m", "x_joint_base_400m"),
    "joint_direct_ks2": ("pred_x_joint_direct_ks2", "x_joint_direct_ks2"), "ks_direct0_400": ("pred_ks_direct_s0_400m", "ks_direct_s0_400m"),
    "ssf200": ("pred_ssf3_200m", "ssf3_200m"), "ssf4_200": ("pred_ssf4_200m", "ssf4_200m"), "ssf11": ("pred_ssf3_11ep", "ssf3_11ep"),
    "joint_base": ("pred_x_joint_base", "x_joint_base"), "joint_direct": ("pred_x_joint_direct", "x_joint_direct"),
    "joint_k24": ("pred_x_joint_base_k24", "x_joint_base_k24"), "joint_k36": ("pred_x_joint_base_k36", "x_joint_base_k36"),
    "h2jk_base": ("pred_x_h2jk_base", "x_h2jk_base"), "h2jk_direct": ("pred_x_h2jk_direct", "x_h2jk_direct"),
}


def have(folder):
    d = os.path.join(C, folder)
    return os.path.isdir(d) and all(os.path.getsize(os.path.join(d, r + ".npz")) > 0 if os.path.exists(os.path.join(d, r + ".npz")) else False for r in ROOTS)


def finished(run):
    """A run is finished when its session log, fetched fresh, has the closing line with rc=0."""
    log = os.path.join(C, run + ".log")
    subprocess.run([VCP, f"{ARC}/onesky_v3/{run}/session.log", log], capture_output=True)
    txt = open(log, errors="replace").read() if os.path.exists(log) else ""
    return "done rc=0" in txt or "fit exit=0" in txt  # the closing line is sometimes lost when a session ends; predictions are written before "fit exit"


def fetch(folder, method):
    if not finished(method):
        return False
    os.makedirs(os.path.join(C, folder), exist_ok=True)
    for r in ROOTS:
        dst = os.path.join(C, folder, r + ".npz")
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            subprocess.run([VCP, f"{ARC}/protocol/v1/pred/SMACS/{method}/dither/{r}.npz", dst], capture_output=True)
    return have(folder)


avail = {}
for key, (folder, method) in METHODS.items():
    ok = have(folder) or (method is not None and fetch(folder, method))
    if ok:
        avail[key] = os.path.join(C, folder)
print("available:", sorted(avail))


def score(name, keys, ref, bands=""):
    keys = [k for k in keys if k in avail]
    if ref not in keys:
        return
    cmd = [sys.executable, H + "/score_common.py", "--heldout", C + "/heldout", "--kept", C + "/xpred_lat_base_s0", "--reference", ref,
           "--out", f"{OUT}/{name}.json", "--methods"] + [f"{k}={avail[k]}" for k in keys] + (["--bands", bands] if bands else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(name, "FAILED", r.stderr[-400:])
    else:
        print(name, r.stdout.splitlines()[0])


# everything fitted on JWST alone, the comparator, and the joint fits, against the official pipeline
score("jwst_all", ["pipeline", "proto0", "proto1", "base0", "base1", "direct0", "direct1", "dfloor02", "direct0_400", "base0_400", "ks_base0", "ks_base1",
                   "ks_direct0", "ks_direct1", "ks_direct2", "ks_direct0_400", "joint_direct_ks", "ks_aff", "ks_flat", "ks_nofloor", "ks_h0", "ks_h1", "joint_base_400", "joint_direct_ks2", "ssf200", "ssf4_200", "ssf11", "joint_base", "joint_direct", "joint_k24", "joint_k36"], "pipeline")
# the HST-sky control at the one filter inside HST's wavelengths
score("jwst_F150W", ["pipeline", "base0", "direct0_400", "joint_base", "h2jk_base", "h2jk_direct"], "pipeline", bands="F150W")
json.dump({"available": sorted(avail)}, open(OUT + "/available.json", "w"))
