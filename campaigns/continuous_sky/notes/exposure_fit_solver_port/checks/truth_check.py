"""Known-truth checks of the solver port (prototype truth problem: one filter, 8 training exposures, noise seed 0).
A. prototype against torchsky with the new solver options (bit comparison).
B. pulls of torchsky's product against the known truth, reference and new solver.
C. the half test (two fits on disjoint halves) through torchsky's half_difference, plain and with an injected scale and shift.
"""
import argparse, copy, dataclasses, json, math, os, sys, time, types
import numpy as np
import torch

PROTO = "/Users/fabbros/src/astroai/torchsky-harness/campaigns/continuous_sky/fieldop_min"
sys.path.insert(0, PROTO); sys.path.insert(0, os.path.join(PROTO, "tests", "truth"))
torch.set_num_threads(1)
import uncertainty_calibration as uc
import truth_problem as tp
from fieldop import uncertainty as PU
import torchsky.map.exposure_fit._uncertainty as TU
from torchsky.map.exposure_fit import _bandpass as tb, _exposures as te, _items as ti, _product as tprod
from torchsky.map.exposure_fit._fit import make_sky
from torchsky.map.exposure_fit._response import FieldOperator
from torchsky.map.exposure_fit._skyfit import _module_state
from torchsky.map.exposure_fit._spectral import spectral_setup
from torchsky.map.exposure_fit import ProductSolver, SkyProduct, half_difference

HERE = os.path.dirname(os.path.abspath(__file__))
uc.OUT = os.path.join(HERE, "truth_states"); uc.KERNEL = os.path.join(uc.OUT, "kernel_truth.pt")
quiet = lambda s: None
FW = tprod.FWHM_PER_SIGMA
RES = {}
T0 = time.time()
def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

def library_side(half=-1):
    model, cfg, exps, st = uc.load_model("items", 8, 0, half=half, log=quiet)
    fset = model.fset
    def conv(f):
        g = tb.Filter(f.name, f.instrument, f.lam_um, f.T)
        for k in ("nodes", "weights", "pivot", "curve_vec"):
            setattr(g, k, getattr(f, k))
        return g
    fset2 = tb.FilterSet([conv(f) for f in fset.filters])
    exps2 = []
    for e in copy.deepcopy(exps):
        d = {f.name: getattr(e, f.name) for f in dataclasses.fields(e)}
        exps2.append(te.Exposure(**d, bandpass=fset2.filters[e.filt], inst_name="A", det_name="A", chan_name="A"))
    cfg2 = types.SimpleNamespace(**vars(cfg))
    meta2 = te.build_meta(exps2, ["A"], ["A"], ["A"])
    with _module_state(item_chunk=cfg2.item_chunk):
        spectral_setup(fset2, cfg2, log=quiet)
        domain = [float(v) for v in ti.SPECTRAL_DOMAIN]
        sky2, N2 = make_sky(exps2, fset2, cfg2, 2.5, "cpu")
        op2 = FieldOperator(cfg2, fset2, meta2, sky2, torch.device("cpu"))
        op2.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()}, strict=True)
    assert all(torch.equal(v, op2.state_dict()[k]) for k, v in model.state_dict().items())
    return dict(model=model, cfg=cfg, exps=exps, st=st, op2=op2, cfg2=cfg2, domain=domain, train2=[e for e in exps2 if e.split == "train"])

def new(L, solver=None, resolution="native", method="circulant", polish=True, samples=0, log=None):
    with _module_state(domain=L["domain"], item_chunk=L["cfg2"].item_chunk):
        return tprod.compute(L["op2"], L["train2"], [0], resolution=resolution, method=method, polish=polish, samples=samples, batch_pixels=16000,
                             solver=solver, log=log)

def proto_new(L, restrict=0, resolution="auto"):
    """The prototype's main() with --unc-precond filter --unc-precision mixed --unc-bkg-basis orth --unc-check 1 --unc-maxiter 150 --unc-accept-tol 1e-2."""
    model, exps, cfg = L["model"], L["exps"], L["cfg"]
    op = PU.SkyNormalOperator(model, exps, cfg, rho=10.0, log=quiet, batch_px=16000, precond_mode="filter", n_regions=8, precision="mixed",
                              bkg_basis="orth", bkg_rcond=1e-4)
    sop = PU.RestrictedOperator(op, factor=restrict, log=quiet) if restrict else op
    PU.operator_checks(op, log=quiet, label="full")
    if sop is not op:
        PU.operator_checks(sop, log=quiet, label="restricted")
    sh = PU.solve_shared(sop, n_samples=0, method="circulant", polish=True, tol=1e-4, maxiter=150, log=quiet, accept_tol=1e-2)
    return PU.band_readout(model, sop, sh, 0, resolution=resolution, log=quiet, rho=10.0, tol=1e-4), op, sh

L = library_side()
pitch, N = L["op2"].sky.pitch, L["op2"].sky.N
say("truth problem: sky pitch", pitch, "nodes", N, "K", L["op2"].sky.K, "training exposures", len(L["train2"]))

# ---------------------------------------------------------------- A. same numbers as the prototype, new options
A = []
for label, restrict in (("per-filter preconditioner, mixed precision, orthonormal backgrounds, checks; full grid", 0),
                        ("the same, solve restricted to band images at twice the sky pitch", 2)):
    fwhm = 0.11 * FW
    ref, pop, sh = proto_new(L, restrict, resolution=float(fwhm) / FW)
    logs = []
    nw = new(L, ProductSolver.for_real_data(restrict_pitch_arcsec=restrict * pitch if restrict else None), resolution=fwhm, log=logs.append)
    cov = ref["covered"]; vref = cov & torch.isfinite(ref["sigma"]) & (ref["sigma"] > 0)
    rec = dict(label=label, image_identical=bool(torch.equal(ref["image"], nw["image"][0])), valid_identical=bool(torch.equal(vref, nw["valid"])),
               std_identical=bool(torch.equal(ref["sigma"][vref], nw["std"][0][vref])), image_max_abs_diff=float((ref["image"] - nw["image"][0]).abs().max()),
               passes=(int(pop.n_apply), int(nw["n_passes"])), iterations=(int(ref["polish"]["iterations"]), int(nw["shared"]["polish"]["iterations"])),
               residual=(float(ref["polish"]["rel_residual"]), float(nw["shared"]["polish"]["rel_residual"])), converged=(sh["polish_converged"], nw["converged"]),
               history=[float(v) for v in nw["shared"]["polish"]["history_all"]])
    A.append(rec)
    say("A:", label, "| image identical", rec["image_identical"], "| std identical", rec["std_identical"], "| valid identical", rec["valid_identical"],
        "| passes", rec["passes"], "| iterations", rec["iterations"], "| residual", rec["residual"], "| converged", rec["converged"])
RES["A"] = A

# ---------------------------------------------------------------- B. pulls against the truth
pop = tp.make_population(); fl = tp.flux_for_snr(pop, n_ref=8)
pf = [(p[0], p[1], p[2], float(F)) for p, F in zip(pop, fl)]
xn = (np.arange(N) - (N - 1) / 2) * pitch
inner = torch.tensor((np.abs(xn)[None, :] < uc.INNER) & (np.abs(xn)[:, None] < uc.INNER))
X, Y = np.meshgrid(xn, xn)
snr_src = np.array([p[3] for p in pop])
def truth_at(s):
    return torch.tensor(uc.truth_product(pf, X.reshape(-1), Y.reshape(-1), s).reshape(N, N))
dbz = L["st"]["bkg_train_mean"] - tp.BKG          # zero-level offset of the fit (the convention, not in std)
B = {}
solvers = {"reference": None,
           "reference_300": ProductSolver(max_iterations=300),
           "real_data": ProductSolver.for_real_data(),
           "real_data_restricted": ProductSolver.for_real_data(restrict_pitch_arcsec=2 * pitch)}
s_res = 0.11
keep = {}
for name, sv in solvers.items():
    t = time.time(); logs = []
    r = new(L, sv, resolution=s_res * FW, log=logs.append)
    tg = truth_at(s_res)
    v = r["valid"] & inner
    err = r["image"][0] + dbz - tg
    z = (err / r["std"][0])[v].numpy()
    Bq = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1)[v.numpy()]
    e_in = err[v].numpy(); coef = np.linalg.lstsq(Bq, e_in, rcond=None)[0]
    zq = (e_in - Bq @ coef) / r["std"][0][v].numpy()
    src = (tg / r["std"][0] >= 5.0) & v
    emp = (tg / r["std"][0] < 1.0) & v
    pol = r["shared"]["polish"]
    B[name] = dict(seconds=time.time() - t, passes=int(r["n_passes"]), iterations=int(pol["iterations"]), residual=float(pol["rel_residual"]), polished=bool(r["polished"]),
                   converged=r["converged"], change_sigma=r["change_sigma"], std_median=float(r["std"][0][v].median()),
                   pull_mean=float(z.mean()), pull_rms=float(np.sqrt((z ** 2).mean())), pull_rms_quadratic_removed=float(np.sqrt((zq ** 2).mean())),
                   pull_rms_sources=float((err / r["std"][0])[src].pow(2).mean().sqrt()), n_source_pixels=int(src.sum()),
                   pull_rms_empty=float((err / r["std"][0])[emp].pow(2).mean().sqrt()), n_empty_pixels=int(emp.sum()),
                   history=[float(h) for h in pol["history_all"]], ritz=(pol.get("ritz_min"), pol.get("ritz_max")))
    keep[name] = dict(image=r["image"][0].clone(), std=r["std"][0].clone(), valid=r["valid"].clone(), truth=tg, err=err.clone())
    say("B:", name, {k: (round(val, 4) if isinstance(val, float) else val) for k, val in B[name].items() if k != "history"})
RES["B"] = B
torch.save({"keep": keep, "inner": inner, "xn": xn, "dbz": dbz, "s_res": s_res, "pitch": pitch}, os.path.join(HERE, "truth_check_maps.pt"))

# ---------------------------------------------------------------- C. the half test
for h in (0, 1):
    if not os.path.exists(os.path.join(uc.OUT, f"state_{uc.tag('items', 8, 0, 0, h)}.pt")):
        say(f"fitting half {h} with the prototype (same fit code as the library, bit for bit)")
        uc.cmd_fit(argparse.Namespace(form="items", noise_seed=0, fit_seed=0, half=h, n_train=8, steps=0))
prods = {}
for name, sv in (("reference", None), ("real_data", ProductSolver.for_real_data())):
    ps = []
    for h in (0, 1):
        Lh = library_side(half=h)
        r = new(Lh, sv, resolution=s_res * FW)
        hdr = tprod.tangent_header((N, N), pitch, -(N - 1) / 2 * pitch, -(N - 1) / 2 * pitch, 150.0, 2.0, "MJy/sr")
        ps.append(SkyProduct(image=r["image"].float(), std=r["std"].float(), valid=r["valid"] & inner, bands=("A1",), resolution_fwhm_arcsec=(s_res * FW,),
                             unit="MJy/sr", header=hdr, pitch_arcsec=float(pitch), zero_level_convention="", polished=r["polished"], method=r["method"],
                             n_samples=0, truncated=False, residual=r["residual"], n_passes=r["n_passes"], notes=(), converged=r["converged"]))
        say("C:", name, "half", h, "training exposures", len(Lh["train2"]), "polished", r["polished"], "residual", round(r["residual"], 5), "converged", r["converged"])
    prods[name] = ps
    hd = half_difference(ps[0], ps[1], source_snr=20.0)
    RES.setdefault("C", {})[name] = {k: v for k, v in hd.items() if not torch.is_tensor(v)}
    say("C:", name, "half difference:", {k: v for k, v in hd.items() if not torch.is_tensor(v)})
    # injected response difference: product a scaled by 1.03 and shifted by 5 mas along X (exact Fourier shift of the image)
    a0 = ps[0]
    img = a0.image[0].double()
    fx = torch.fft.fftfreq(N, d=pitch)
    sh = torch.fft.ifft2(torch.fft.fft2(img) * torch.exp(-2j * math.pi * fx[None, :] * 0.005)).real
    a1 = dataclasses.replace(a0, image=(1.03 * sh)[None].float())
    hd2 = half_difference(a1, ps[1], source_snr=20.0)
    RES["C"][name + "_injected_3pc_5mas"] = {k: v for k, v in hd2.items() if not torch.is_tensor(v)}
    say("C:", name, "with injected +3% scale, +5 mas X shift:", {k: v for k, v in hd2.items() if not torch.is_tensor(v)})
    torch.save({"a": ps[0], "b": ps[1], "hd": hd, "a_injected": a1, "hd_injected": hd2}, os.path.join(HERE, f"truth_check_halves_{name}.pt"))
json.dump(RES, open(os.path.join(HERE, "truth_check.json"), "w"), indent=1, default=str)
say("done")
