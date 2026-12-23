"""Per-exposure tensors on a common detector-aligned tangent grid (one grid per NIRCam LW module)."""

from common import DATA
import glob, math, sys, time, torch, torchfits
from torchsky.wcs import WCS

torch.set_num_threads(1)
H = 0.032  # grid pitch [arcsec]
NG = 4352  # nodes per axis
OUT = DATA + "smacs/pt/"
import os

os.makedirs(OUT, exist_ok=True)
DEG = math.pi / 180


def tan(ra, dec, ra0, dec0):
    ra, dec = ra * DEG, dec * DEG
    a0, d0 = ra0 * DEG, dec0 * DEG
    c = torch.sin(dec) * math.sin(d0) + torch.cos(dec) * math.cos(d0) * torch.cos(ra - a0)
    return (
        torch.cos(dec) * torch.sin(ra - a0) / c / DEG * 3600,
        (
            torch.cos(dec0 * DEG * torch.ones(1, dtype=torch.float64)) * torch.sin(dec)
            - math.sin(d0) * torch.cos(dec) * torch.cos(ra - a0)
        )
        / c
        / DEG
        * 3600,
    )


def frame(mod):
    p = DATA + f"smacs/jw02736001001_02101_00001_nrc{mod}long_cal.fits"
    w = WCS(dict(torchfits.read_header(p, 1)))
    x = torch.tensor([1023.5, 1033.5, 1023.5], dtype=torch.float64)
    y = torch.tensor([1023.5, 1023.5, 1033.5], dtype=torch.float64)
    ra, dec = w.pixel_to_world(x, y)
    ra0, dec0 = float(ra[0]), float(dec[0])
    xi, eta = tan(ra, dec, ra0, dec0)
    ex = torch.stack([xi[1] - xi[0], eta[1] - eta[0]])
    ex = ex / ex.norm()
    ey = torch.stack([xi[2] - xi[0], eta[2] - eta[0]])
    s = ex[0] * ey[1] - ex[1] * ey[0]
    ey = torch.stack([-ex[1], ex[0]]) * (1.0 if s > 0 else -1.0)
    return ra0, dec0, ex, ey


def one(p):
    o = OUT + os.path.basename(p).replace("_cal.fits", ".pt")
    if os.path.exists(o):
        return
    mod = "a" if "nrcalong" in p else "b"
    ra0, dec0, ex, ey = frame(mod)
    h = torchfits.read_header(p, 1)
    h0 = torchfits.read_header(p, 0)
    d = torchfits.read(p, hdu=1).float()
    dq = torchfits.read(p, hdu=3)
    vp = torchfits.read(p, hdu=5).float()
    vr = torchfits.read(p, hdu=6).float()
    w = WCS(dict(h))
    yy, xx = torch.meshgrid(
        torch.arange(2048, dtype=torch.float64), torch.arange(2048, dtype=torch.float64), indexing="ij"
    )
    ra, dec = w.pixel_to_world(xx.reshape(-1), yy.reshape(-1))
    xi, eta = tan(ra, dec, ra0, dec0)
    X = ((xi * ex[0] + eta * ex[1]) / H + (NG - 1) / 2).reshape(2048, 2048).float()
    Y = ((xi * ey[0] + eta * ey[1]) / H + (NG - 1) / 2).reshape(2048, 2048).float()
    m = ((dq.to(torch.int64) & 1) == 0) & torch.isfinite(d) & torch.isfinite(vr) & (vr > 0) & torch.isfinite(vp)
    d = torch.where(m, d, torch.zeros_like(d))
    vr = torch.where(m, vr, torch.ones_like(vr))
    vp = torch.where(m, vp, torch.zeros_like(vp))
    torch.save(
        dict(
            X=X,
            Y=Y,
            d=d,
            vr=vr,
            vp=vp,
            m=m,
            band=h0["FILTER"],
            mod=mod,
            name=os.path.basename(p)[:-9],
            photmjsr=h["PHOTMJSR"],
            texp=h0["EFFEXPTM"],
        ),
        o,
    )
    print(
        os.path.basename(o),
        float(m.float().mean()),
        float(d[m].median()),
        float(vr[m].median()) ** 0.5,
        float(vp[m].median()) ** 0.5,
        float(X.min()),
        float(X.max()),
        float(Y.min()),
        float(Y.max()),
        flush=True,
    )


if __name__ == "__main__":
    fs = sorted(glob.glob(DATA + "smacs/*_cal.fits"))
    k, n = int(sys.argv[1]), int(sys.argv[2])
    for p in fs[k::n]:
        one(p)
