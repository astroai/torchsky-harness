"""One exposure per filter: the best coadd, the new sky from the same exposure, and the best coadd of all nine as the reference.
usage: box_picture_one_exposure.py CKPT OUT.png THREADS"""

import sys
from box_picture import *


def colour(x, cut, u, top=0.8, a=0.012):
    x = (x * u)[cut] * torch.tensor([1.25, 1.0, 0.95])[:, None, None]
    I = x.mean(0).clamp(min=1e-6)
    f = torch.asinh(I / a) / math.asinh(top / a)
    return (x.clamp(min=0) / I * f).clamp(0, 1).flip(0).permute(1, 2, 0).numpy()


if __name__ == "__main__":
    ck, out, th = sys.argv[1:4]
    torch.set_num_threads(int(th))
    bands = ["F277W", "F356W", "F444W"]
    one = lambda b: [[k for k in range(1, 10) if k not in HELD[b]][2]]
    u = torch.tensor([SIG[b] for b in bands])[:, None, None]
    co = lambda q, s: torch.stack(
        [blur(m[0], s) / blur(m[1], s).clamp(min=0.02 * float(m[1].median() + 1e-3)) for m in q]
    )
    if not os.path.exists(out.replace(".png", ".pt")):
        q1 = torch.stack([maps(b, one(b)) for b in bands])
        S, V = rule(ck, q1, bands)
        Z = torch.stack([polish(S[i], V[i], b, one(b), bx, SIG[b]) for i, b in enumerate(bands)])
        torch.save(
            dict(sky=Z, coadd1=co(q1, 1.0), coadd9=co(torch.stack([maps(b, list(range(1, 10))) for b in bands]), 0.7)),
            out.replace(".png", ".pt"),
        )
    d = torch.load(out.replace(".png", ".pt"))
    cut = (slice(None), slice(241, 501), slice(465, 725))
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.35), dpi=150)
    for a_, k, t in zip(
        ax,
        ("coadd1", "sky", "coadd9"),
        (
            "One exposure per filter: best coadd",
            "The same exposure per filter: new sky",
            "Nine exposures per filter: best coadd",
        ),
    ):
        a_.imshow(colour(d[k], cut, u), origin="lower", interpolation="bicubic")
        a_.set_title(t, fontsize=14, loc="left")
        a_.axis("off")
    fig.subplots_adjust(0.004, 0.004, 0.996, 0.94, 0.012, 0)
    fig.savefig(out)
    print("saved", out)
