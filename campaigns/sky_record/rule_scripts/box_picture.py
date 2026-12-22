"""The One Sky box in colour: the best coadd of the seven training exposures per filter, and the new sky from the same exposures.
usage: box_picture.py CKPT OUT.png THREADS"""

import sys
from box_predict import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def blur(z, sg):
    r = int(3.5 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    return F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)), g[None, None, None, :], padding=(0, r)
    )[0, 0]


if __name__ == "__main__":
    ck, out, th = sys.argv[1:4]
    torch.set_num_threads(int(th))
    bands = ["F277W", "F356W", "F444W"]
    use = lambda b: [k for k in range(1, 10) if k not in HELD[b]]
    q = torch.stack([maps(b, use(b)) for b in bands])
    S, V = rule(ck, q, bands)
    Z = torch.stack([polish(S[i], V[i], b, use(b), bx, SIG[b]) for i, b in enumerate(bands)])
    C = torch.stack([blur(m[0], 0.7) / blur(m[1], 0.7).clamp(min=0.02 * float(m[1].median() + 1e-3)) for m in q])
    torch.save(dict(sky=Z, rule=S, var=V, coadd=C), out.replace(".png", ".pt"))
    c = 608
    h = 313
    cut = (slice(None), slice(c - h, c + h), slice(c - h, c + h))
    u = torch.tensor([SIG[b] for b in bands])[:, None, None]

    def rgb(x):
        x = (x * u)[cut] * torch.tensor([1.25, 1.0, 0.95])[:, None, None]
        I = x.mean(0).clamp(min=1e-6)
        m, a = -0.004, 0.012
        f = torch.asinh((I - m).clamp(min=0) / a) / math.asinh(2.5 / a)
        y = (x - m).clamp(min=0) / (I - m).clamp(min=1e-6) * f
        return y.clamp(0, 1).flip(0).permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(1, 2, figsize=(13.2, 6.75), dpi=100)
    for a_, x, t in zip(ax, (C, Z), ("Best coadd of seven exposures per filter", "New sky from the same exposures")):
        a_.imshow(rgb(x), origin="lower", interpolation="nearest")
        a_.set_title(t, fontsize=15, loc="left")
        a_.axis("off")
    fig.subplots_adjust(0.004, 0.004, 0.996, 0.94, 0.012, 0)
    fig.savefig(out)
    print("saved", out)
