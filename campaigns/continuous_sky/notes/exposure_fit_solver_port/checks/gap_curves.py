"""Residual curves of the Gauss-Newton solve on the small gap field (reference and real-data solvers), through the library's own compute."""
import json, sys, torch
sys.path.insert(0, "tests")
import test_exposure_fit_product as tp
import torchsky.map.exposure_fit._product as prod
from torchsky.map.exposure_fit import ProductSolver
from torchsky.map.exposure_fit._skyfit import _module_state
obs, sf = tp._gap_fit()
op = sf.operator
recs, unit = prod.training_records(sf, list(obs))
out = {}
for name, sv in (("reference", ProductSolver(max_iterations=120)),
                 ("real_data", ProductSolver.for_real_data(max_iterations=120, accept_tolerance=0.99)),
                 ("real_data_restricted", ProductSolver.for_real_data(restrict_pitch_arcsec=0.16, max_iterations=120, accept_tolerance=0.99))):
    with _module_state(domain=sf._domain(), item_chunk=op.cfg.item_chunk):
        r = prod.compute(op, recs, [0, 1, 2], resolution=0.4, solver=sv)
    pol = r["shared"]["polish"]
    out[name] = dict(history=[float(h) for h in pol["history_all"]], ritz=(pol["ritz_min"], pol["ritz_max"]), residual=float(pol["rel_residual"]), passes=int(r["n_passes"]))
    print(name, out[name]["residual"], out[name]["ritz"], flush=True)
json.dump(out, open(sys.argv[1], "w"))
