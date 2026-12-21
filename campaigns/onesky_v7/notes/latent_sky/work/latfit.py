import sys, time, torch
from torchsky.map.exposure_fit._items import ItemSky, RBFBasis
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
def find(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from find(v, pre + k + ".")
        elif hasattr(v, "shape") and k.endswith("lc"): yield pre + k, v
keys = list(find(sd)); print([(k, tuple(v.shape)) for k, v in keys])
lc = keys[0][1].float()
N, K = lc.shape[-2], lc.shape[-1]
torch.set_num_threads(2)
for d, T, H, steps in [(6, 16, 64, 400), (6, 16, 64, 3000), (6, 32, 128, 3000), (11, 32, 128, 3000)]:
    torch.manual_seed(0)
    sky = ItemSky(torch.ones(K, 9, 9), 0.08, RBFBasis(K), N, seed=1)
    sky.lc.data.copy_(lc.reshape(sky.lc.shape))
    t = time.time(); sky.enable_latents(d, templates=T, hidden=H, fit_steps=steps)
    with torch.no_grad():
        dec = sky.log_coeffs(0).double(); y = sky.lc.data[0].double()
        la = torch.logsumexp(y, 1); top = torch.softmax(y, 1) > 0.05
        br = la > torch.quantile(la, 0.99)
        e = (dec - y)
        print(f"d={d} templates={T} hidden={H} steps={steps}: {sky.latent_report['rms_log_main_coefficients']:.4f} all items; brightest 1%: {e[br][top[br]].pow(2).mean().sqrt():.4f}; kl {sky.latent_report['kl_flux_weighted']:.5f}; {time.time()-t:.0f} s", flush=True)
