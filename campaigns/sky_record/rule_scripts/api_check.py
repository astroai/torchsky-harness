"""The same sky through the small API and through the scripts: the 20 arcsec box, three JWST bands, seven exposures each.
usage: api_check.py CKPT THREADS"""

from common import DATA
import sys, time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dataclasses import replace
import torch, tree4, polish as P, box_predict as B
from sky_record import Around, Exposure, Grid, Response, gather, infer, predict
from rule import Band, Learned, Rule


class Placed(Exposure):
    """An exposure whose distortion was solved beforehand: X, Y are the grid positions of its pixels."""

    def on(self, grid, x, y):
        return self.wcs["X"][y, x], self.wcs["Y"][y, x]


def exposure(b, k, kernel):
    e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt", mmap=True)
    X, Y = e["X"] - B.bx[0], e["Y"] - B.bx[2]
    r, c = torch.nonzero((X > -9) & (X < B.bx[1] - B.bx[0] + 9) & (Y > -9) & (Y < B.bx[3] - B.bx[2] + 9), as_tuple=True)
    s = (slice(int(r.min()), int(r.max()) + 1), slice(int(c.min()), int(c.max()) + 1))
    return Placed(
        e["d"][s].clone(),
        e["vb"][s].clone(),
        dict(X=X[s].clone(), Y=Y[s].clone()),
        Response(kernel[None]),
        b,
        e["ok"][s].clone(),
    ), float(e["kap"])


if __name__ == "__main__":
    ck, th = sys.argv[1:3]
    torch.set_num_threads(int(th))
    bands = (sys.argv[3] if len(sys.argv) > 3 else "F277W,F356W,F444W").split(",")
    n = (B.bx[3] - B.bx[2], B.bx[1] - B.bx[0])
    grid = Grid.tan(110.8, -73.45, 0.032, n)
    c = torch.load(ck, weights_only=False)
    rule = Rule(c["args"]["C"])
    rule.load_state_dict(c["net"])
    known = {b: Band(tree4.LAM[b], tree4.FWHM[b], B.SIG[b]) for b in bands}
    q = [
        exposure(b, k, torch.load(DATA + f"smacs/K_b_{b}.pt"))
        for b in bands
        for k in range(1, 10)
        if k not in B.HELD[b]
    ]
    m = torch.stack([B.maps(b, [k for k in range(1, 10) if k not in B.HELD[b]]) for b in bands])
    S, V = B.rule(ck, m, bands)
    noisy = lambda sky: [replace(e, variance=e.variance + kap * predict(sky, e).clamp(min=0)) for e, kap in q]
    t = time.time()
    first = infer(gather([e for e, _ in q], grid, order=2), Learned(rule, known))
    print("API: rule", round(time.time() - t, 1), "s")
    first = infer(gather(noisy(first), grid, order=2), Learned(rule, known))
    print("API: rule again, with the noise of the sources", round(time.time() - t, 1), "s")
    sky = infer(gather(noisy(first), grid, sky=first), Around(first, iterations=20))
    sky = infer(gather(noisy(sky), grid, sky=sky), Around(first, start=sky, iterations=20))
    print("API: solve, two passes", round(time.time() - t, 1), "s", flush=True)
    for i, b in enumerate(bands):
        s = B.SIG[b]
        Z = P.polish(S[i], V[i], b, [k for k in range(1, 10) if k not in B.HELD[b]], B.bx, s)
        z = (slice(40, -40), slice(40, -40))
        for name, x, y in (("rule", first.mean[i, 0] / s, S[i]), ("solve", sky.mean[i, 0] / s, Z)):
            d = (x - y)[z]
            hi = y[z] > 50
            print(
                b,
                name,
                "API - scripts: rms where faint (noise units)",
                round(float(d[y[z] < 3].std()), 4),
                " median relative difference where bright",
                round(float((d[hi] / y[z][hi]).abs().median()), 4),
                flush=True,
            )
