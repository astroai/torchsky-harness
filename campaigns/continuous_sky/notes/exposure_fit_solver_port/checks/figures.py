import json, math, sys
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "tests")
SP, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
INK, BLUE, ORANGE, GREEN, GREY = "#1b1f24", "#2f6fbd", "#d9722b", "#2e8b57", "#8a939e"
maps = torch.load(f"{SP}/truth_check_maps.pt", weights_only=False)
res = json.load(open(f"{SP}/truth_check.json"))
gap = json.load(open(f"{SP}/gap_curves.json"))
xn, inner = maps["xn"], maps["inner"].numpy()
ext = [xn[0], xn[-1], xn[0], xn[-1]]
gauss = lambda z: np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)

# ------------------------------------------------------------------ figure 1: the product against the known truth
k = maps["keep"]["real_data"]
img, std, valid, truth, err = [k[n].numpy() for n in ("image", "std", "valid", "truth", "err")]
v = valid & inner
pull = np.where(v, err / np.where(std > 0, std, 1), np.nan)
fig, ax = plt.subplots(1, 5, figsize=(17.5, 3.5), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.1]}, constrained_layout=True)
st = lambda a: np.arcsinh(a / 0.3)
vm = st(np.nanmax(truth))
for a, (im, title, kw) in zip(ax[:4], [
        (st(truth), "true sky (0.26\" FWHM)", dict(cmap="magma", vmin=st(-0.3), vmax=vm)),
        (st(img + maps["dbz"]), "torchsky product", dict(cmap="magma", vmin=st(-0.3), vmax=vm)),
        (np.where(valid, std, np.nan), "standard deviation", dict(cmap="viridis")),
        (pull, "pull = (product − truth) / std", dict(cmap="RdBu_r", vmin=-4, vmax=4))]):
    h = a.imshow(im, origin="lower", extent=ext, **kw)
    a.set_title(title); a.set_xlabel("X [arcsec]")
    a.plot([-1.5, 1.5, 1.5, -1.5, -1.5], [-1.5, -1.5, 1.5, 1.5, -1.5], color="w" if kw["cmap"] != "RdBu_r" else INK, lw=0.6, ls=":")
    plt.colorbar(h, ax=a, fraction=0.046, pad=0.02)
ax[0].set_ylabel("Y [arcsec]")
z = pull[v]
b = np.linspace(-5, 5, 41)
ax[4].hist(z, bins=b, density=True, color=BLUE, alpha=0.55)
zz = np.linspace(-5, 5, 300)
ax[4].plot(zz, gauss(zz), color=INK, lw=1.2)
B = res["B"]["real_data"]
ax[4].set_title("pulls, inner 3\" × 3\" (line: unit Gaussian)")
ax[4].text(0.02, 0.98, f"all: rms {np.sqrt((z**2).mean()):.2f}\nsky < 1σ: {B['pull_rms_empty']:.2f}\nsky ≥ 5σ: {B['pull_rms_sources']:.2f}\nmean {B['pull_mean']:+.2f}", transform=ax[4].transAxes, va="top", fontsize=8)
ax[4].set_xlabel("pull")
fig.suptitle("Known-truth problem (one filter, 8 exposures): the sky (fit plus one Gauss-Newton step) and its uncertainty from torchsky, real-data solver, 32 passes", fontsize=11)
fig.savefig(f"{OUT}/known_truth_product.png"); plt.close(fig)

# ------------------------------------------------------------------ figure 2: convergence
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for name, lab, c in (("reference", "reference solver (one Fourier model, float32)", GREY), ("real_data", "real-data solver (per-filter, mixed precision, orthonormal backgrounds)", BLUE),
                     ("real_data_restricted", "real-data solver, band images at twice the sky pitch", ORANGE)):
    h = res["B"][name]["history"]
    ax[0].semilogy(range(1, len(h) + 1), h, color=c, lw=1.6, label=f"{lab}: {len(h)} iterations")
    h = gap[name]["history"]
    ax[1].semilogy(range(1, len(h) + 1), h, color=c, lw=1.6, label=f"{lab.split(' (')[0]}: {h[-1]:.2f} at {len(h)}" if h[-1] > 0.01 else f"{lab.split(' (')[0]}: {h[-1]:.3f} at {len(h)}")
ax[0].axhline(1e-4, color=INK, lw=0.6, ls=":"); ax[0].text(1, 1.15e-4, "stopping tolerance 1e-4", fontsize=7.5)
ax[0].set_title("Known-truth problem: 101 × 101 nodes, one filter, uniform coverage")
ax[1].set_title("Small test field: chip gap on the box centre in one filter,\nnearly collinear backgrounds (condition number 1.5e9)")
for a in ax:
    a.set_xlabel("conjugate-gradient iteration"); a.set_ylabel("relative residual"); a.legend(fontsize=7.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
fig.suptitle("Gauss-Newton step: relative residual of the solve", y=1.0, fontsize=11)
fig.savefig(f"{OUT}/solver_convergence.png"); plt.close(fig)

# ------------------------------------------------------------------ figure 3: the half test
hv = torch.load(f"{SP}/truth_check_halves_real_data.pt", weights_only=False)
hd = hv["hd"]
import test_exposure_fit_product as tp
from torchsky.map.exposure_fit import half_difference
a, b = tp._source_pair(scale=1.03, shift=(0.005, 0.0))
r = half_difference(a, b)
fig, ax = plt.subplots(2, 3, figsize=(12.5, 7.4))
p = hd["pull"][0].numpy()
h = ax[0, 0].imshow(p, origin="lower", extent=ext, cmap="RdBu_r", vmin=-4, vmax=4); plt.colorbar(h, ax=ax[0, 0], fraction=0.046)
ax[0, 0].set_title("known-truth problem, two fits on 4 + 4 exposures:\npull = (a − b) / sqrt(std_a² + std_b²)")
m = 0.5 * (hv["a"].image[0] + hv["b"].image[0]).numpy()
h = ax[0, 1].imshow(np.arcsinh(m / 0.3), origin="lower", extent=ext, cmap="magma"); plt.colorbar(h, ax=ax[0, 1], fraction=0.046)
ax[0, 1].set_title("mean of the two half products")
z = p[np.isfinite(p)]
ax[0, 2].hist(z, bins=b_ if (b_ := np.linspace(-5, 5, 41)) is not None else 40, density=True, color=BLUE, alpha=0.55)
ax[0, 2].plot(zz, gauss(zz), color=INK, lw=1.2)
ax[0, 2].set_title("half-difference pulls")
ax[0, 2].text(0.03, 0.97, f"all: rms {hd['rms'][0]:.2f}\nempty sky: rms {hd['rms_empty'][0]:.2f}\non sources: rms {hd['rms_sources'][0]:.2f}\nasked: 0.9 to 1.2", transform=ax[0, 2].transAxes, va="top", fontsize=8.5)
e2 = [-3.2, 3.2, -3.2, 3.2]
for a_, key, title in ((ax[1, 0], "pull", "synthetic pair, one product 3 % brighter and 5 mas off:\nraw pull"), (ax[1, 1], "pull_calibrated", "the same after the fit of the common terms,\nwith the calibration term")):
    h = a_.imshow(r[key][0].numpy(), origin="lower", extent=e2, cmap="RdBu_r", vmin=-6, vmax=6); plt.colorbar(h, ax=a_, fraction=0.046); a_.set_title(title)
snr = ((0.5 * (a.image + b.image)) / (0.5 * torch.sqrt(a.std**2 + b.std**2)))[0].numpy()
src = snr >= 5
bb = np.linspace(-8, 8, 49)
ax[1, 2].hist(r["pull"][0].numpy()[src], bins=bb, density=True, color=ORANGE, alpha=0.55, label=f"raw, on sources: rms {r['rms_sources'][0]:.2f}")
ax[1, 2].hist(r["pull_calibrated"][0].numpy()[src], bins=bb, density=True, color=GREEN, alpha=0.55, label=f"calibrated: rms {r['rms_sources_calibrated'][0]:.2f}")
ax[1, 2].plot(zz, gauss(zz), color=INK, lw=1.2)
ax[1, 2].set_title("pulls on sources")
ax[1, 2].text(0.03, 0.80, f"recovered scale {100 * r['scale'][0]:+.2f} % (injected +3)\nrecovered shift ({1e3 * r['shift_arcsec'][0][0]:+.2f}, {1e3 * r['shift_arcsec'][0][1]:+.2f}) mas (injected +5, 0)\n{r['n_sources'][0]} sources", transform=ax[1, 2].transAxes, va="top", fontsize=8.5)
ax[1, 2].legend(fontsize=7.5, frameon=False, loc="upper right")
for a_ in ax[:, :2].ravel():
    a_.set_xlabel("X [arcsec]"); a_.set_ylabel("Y [arcsec]")
for a_ in ax[:, 2]:
    a_.set_xlabel("pull")
fig.suptitle("The half test: two fits on disjoint halves of the exposures, compared through half_difference", y=0.99, fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/half_test.png"); plt.close(fig)
print(json.dumps({"synthetic": {k_: v_ for k_, v_ in r.items() if not torch.is_tensor(v_)}}, default=str))
