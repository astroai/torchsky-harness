"""Put one band on the frame of another.  Two visits of a telescope can disagree by several pixels, and register.py only aligns the exposures of one
band with each other.  The shift of each tile of 512 cells comes from the peak of a cross-correlation of the two skies; a robust linear fit over the
tiles (shift, rotation, scale, shear) is applied to the positions of BAND.  Run clean.py and maps.py for BAND afterwards.
usage: align_bands.py REFERENCE_BAND BAND THREADS [measure]"""

from common import *

a, b = sys.argv[1:3]
torch.set_num_threads(int(sys.argv[3]))
T = 512


def sky(q):
    z = torch.load(ROOT + f"ref_b_{q}.pt")["M"]
    s = json.load(open(ROOT + f"sig_{q}.json"))
    return torch.asinh(z / s / 2)


A, B = sky(a), sky(b)
win = torch.hann_window(T, periodic=False)
win = win[:, None] * win[None]


def peak(x, y, x0, y0):
    """offset of B from A in the tile at (x, y), with A cut at (x - x0, y - y0)"""
    p, q = A[y - y0 : y - y0 + T, x - x0 : x - x0 + T], B[y : y + T, x : x + T]
    p, q = (win * (z - z.mean()) for z in (p, q))
    c = torch.fft.fftshift(torch.fft.irfft2(torch.fft.rfft2(p).conj() * torch.fft.rfft2(q), s=(T, T)))
    c = c / ((p**2).sum() * (q**2).sum()).sqrt()
    i = int(c.argmax())
    v, u = i // T, i % T
    if not (0 < u < T - 1 and 0 < v < T - 1):
        return None
    g = lambda l, m, r: float((l - r) / (2 * (l - 2 * m + r)))
    return (
        u - T // 2 + g(c[v, u - 1], c[v, u], c[v, u + 1]),
        v - T // 2 + g(c[v - 1, u], c[v, u], c[v + 1, u]),
        float(c[v, u]),
    )


def tiles(x0, y0):
    r = []
    for y in range(256, NG - T - 255, 256):
        for x in range(256, NG - T - 255, 256):
            z = peak(x, y, x0, y0)
            if z and z[2] > 0.6 and abs(z[0]) < 40 and abs(z[1]) < 40:
                r.append((x + T / 2, y + T / 2, z[0] + x0, z[1] + y0, z[2]))
    return torch.tensor(r)


r = tiles(0, 0)
x0, y0 = (int(round(float(r[:, k].median()))) for k in (2, 3))
r = tiles(x0, y0)
G = torch.stack([torch.ones(len(r)), r[:, 0] / NG * 2 - 1, r[:, 1] / NG * 2 - 1], 1).double()
fit = torch.zeros(3, 2).double()
w = torch.ones(len(r)).double()
for _ in range(20):
    fit = torch.linalg.solve((G * w[:, None]).T @ G, (G * w[:, None]).T @ r[:, 2:4].double())
    e = (r[:, 2:4] - G @ fit).norm(dim=1)
    s = float(e.median())
    w = torch.where(e < 2 * s, 1.0, 2 * s / e)
print(
    f"{b} against {a}: {len(r)} tiles, shift (cells) {[round(float(v), 3) for v in fit[0]]}, change to the edge {[[round(float(v), 3) for v in q] for q in fit[1:]]}, scatter of one tile {s:.3f} cells",
    flush=True,
)
if len(sys.argv) < 5:
    for k in KS[b]:
        e = torch.load(path(b, "b", k))
        g = torch.stack([torch.ones_like(e["X"]), e["X"] / NG * 2 - 1, e["Y"] / NG * 2 - 1], -1) @ fit.float()
        e["X"] = e["X"] - g[..., 0]
        e["Y"] = e["Y"] - g[..., 1]
        torch.save(e, path(b, "b", k))
    print("positions of", b, "moved")
