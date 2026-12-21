"""Multi-instrument sky simulator with an analytic truth.

The truth is a sum of Gaussian components, each with its own spectrum:

    I(x, lam) = sum_k sed_k(lam) N(x; mu_k, C_k)        [flux / arcsec^2 / unit lam]

so it can be evaluated exactly at any position, wavelength, PSF width and
passband. Exposures are rendered by an independent path (dense supersampling of
the PSF-convolved components on each native pixel grid); nothing here is shared
with the model in ``mrfield.py`` except the WCS and the passband tables.

Coordinates: tangent-plane offsets (xi east, eta north) in arcsec about
(RA0, DEC0). Wavelengths in micron.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dfield
import math

import torch
from torch import Tensor

from torchsky.wcs import WCS

DT = torch.float64
RA0, DEC0 = 150.0, 2.0
DEG = math.pi / 180.0
ARCSEC = DEG / 3600.0
FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))

# Fine wavelength grid used for every passband integral (0.5 nm steps).
LAM = torch.linspace(0.36, 2.50, 4281, dtype=DT)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def tan_forward(ra_deg: Tensor, dec_deg: Tensor) -> tuple[Tensor, Tensor]:
    """Gnomonic projection about (RA0, DEC0); returns (xi, eta) in arcsec."""
    ra, dec = ra_deg * DEG, dec_deg * DEG
    d0 = DEC0 * DEG
    dra = ra - RA0 * DEG
    cosc = math.sin(d0) * torch.sin(dec) + math.cos(d0) * torch.cos(dec) * torch.cos(dra)
    xi = torch.cos(dec) * torch.sin(dra) / cosc
    eta = (math.cos(d0) * torch.sin(dec) - math.sin(d0) * torch.cos(dec) * torch.cos(dra)) / cosc
    return xi / ARCSEC, eta / ARCSEC


def tan_inverse(xi: float, eta: float) -> tuple[float, float]:
    """Inverse gnomonic projection; returns (ra_deg, dec_deg)."""
    x, y = xi * ARCSEC, eta * ARCSEC
    d0 = DEC0 * DEG
    rho = math.hypot(x, y)
    if rho == 0.0:
        return RA0, DEC0
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(d0) + y * math.sin(c) * math.cos(d0) / rho)
    ra = RA0 * DEG + math.atan2(
        x * math.sin(c), rho * math.cos(d0) * math.cos(c) - y * math.sin(d0) * math.sin(c)
    )
    return ra / DEG, dec / DEG


# --------------------------------------------------------------------------
# passbands
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Band:
    name: str
    throughput: Tensor  # on LAM

    @property
    def center(self) -> float:
        return float((LAM * self.throughput).sum() / self.throughput.sum())

    @property
    def lo_hi(self) -> tuple[float, float]:
        on = LAM[self.throughput > 0.01 * self.throughput.max()]
        return float(on[0]), float(on[-1])


def tophat(name: str, lo: float, hi: float, edge: float = 0.004) -> Band:
    t = torch.sigmoid((LAM - lo) / edge) * torch.sigmoid((hi - LAM) / edge)
    return Band(name, t)


def gaussian_band(name: str, center: float, fwhm: float) -> Band:
    s = fwhm / FWHM
    return Band(name, torch.exp(-0.5 * ((LAM - center) / s) ** 2))


def band_average(spectra: Tensor, band: Band) -> Tensor:
    """Throughput-weighted mean of spectra[..., n_lam] (uniform LAM grid)."""
    return (spectra * band.throughput).sum(-1) / band.throughput.sum()


# --------------------------------------------------------------------------
# truth sky
# --------------------------------------------------------------------------
@dataclass
class Sky:
    mu: Tensor  # (K, 2) arcsec
    cov: Tensor  # (K, 2, 2) arcsec^2
    sed: Tensor  # (K, n_lam): flux density of the component
    kind: list[str]
    meta: list[dict] = dfield(default_factory=list)  # one entry per object

    def surface_brightness(self, xi: Tensor, eta: Tensor, weights: Tensor, psf_sigma: float) -> Tensor:
        """Exact PSF-convolved, band-weighted intensity at points.

        weights: (K,) or (C, K) spectral weights per component (already band-averaged).
        """
        pts = torch.stack([xi.reshape(-1), eta.reshape(-1)], -1)
        out = _mixture(pts, self.mu, self.cov, weights, psf_sigma)
        return out.reshape(*weights.shape[:-1], *xi.shape)


def _mixture(pts: Tensor, mu: Tensor, cov: Tensor, weights: Tensor, psf_sigma: float) -> Tensor:
    w2 = weights.reshape(-1, weights.shape[-1])
    out = torch.zeros(w2.shape[0], pts.shape[0], dtype=DT)
    eye = torch.eye(2, dtype=DT) * psf_sigma**2
    for k in range(mu.shape[0]):
        c = cov[k] + eye
        det = c[0, 0] * c[1, 1] - c[0, 1] ** 2
        d = pts - mu[k]
        q = (c[1, 1] * d[:, 0] ** 2 - 2 * c[0, 1] * d[:, 0] * d[:, 1] + c[0, 0] * d[:, 1] ** 2) / det
        prof = torch.exp(-0.5 * q) / (2 * math.pi * torch.sqrt(det))
        out += w2[:, k : k + 1] * prof
    return out.reshape(*weights.shape[:-1], pts.shape[0])


def _cov(sig_major: float, q: float, pa: float) -> Tensor:
    c, s = math.cos(pa), math.sin(pa)
    r = torch.tensor([[c, -s], [s, c]], dtype=DT)
    return r @ torch.diag(torch.tensor([sig_major**2, (sig_major * q) ** 2], dtype=DT)) @ r.T


def _sig(x: Tensor) -> Tensor:
    return torch.sigmoid(x)


LINES = ((0.6563, 1.0), (0.5007, 0.55), (0.4861, 0.35), (0.3727, 0.40))


def galaxy_sed(z: float, kind: str, slope: float, ew: float) -> Tensor:
    """Toy galaxy spectrum on LAM: continuum, 4000 A and Lyman breaks, emission lines."""
    lr = LAM / (1.0 + z)
    if kind == "red":
        cont = (lr / 0.55) ** (1.6 + slope) * (0.30 + 0.70 * _sig((lr - 0.40) / 0.008))
        cont = cont * torch.exp(-((lr / 2.2) ** 2))
    else:
        cont = (lr / 0.55) ** (-0.9 + slope) * (0.65 + 0.35 * _sig((lr - 0.40) / 0.010))
    cont = cont * _sig((lr - 0.1216) / 0.002)
    f = cont.clone()
    if ew > 0:
        s_obs = 0.0007 * (1.0 + z)
        for l0, rel in LINES:
            lo = l0 * (1.0 + z)
            c0 = cont[torch.argmin((LAM - lo).abs())]
            f = f + c0 * ew * rel * (1.0 + z) * torch.exp(-0.5 * ((LAM - lo) / s_obs) ** 2) / (
                math.sqrt(2 * math.pi) * s_obs
            )
    return f


def star_sed(temp: float) -> Tensor:
    return LAM**-5 / torch.expm1(14388.0 / (LAM * temp))


def _norm(f: Tensor, flux: float) -> Tensor:
    ref = (LAM > 1.0) & (LAM < 1.6)
    return f * (flux / f[ref].mean())


def make_sky(cfg: dict, seed: int = 11) -> Sky:
    g = torch.Generator().manual_seed(seed)

    def u(lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * torch.rand((), generator=g))

    def logu(lo: float, hi: float) -> float:
        return float(math.exp(u(math.log(lo), math.log(hi))))

    half = cfg["half"]
    mus, covs, seds, kinds, meta = [], [], [], [], []

    def add(mu, cov, sed, kind):
        mus.append(torch.tensor(mu, dtype=DT))
        covs.append(cov)
        seds.append(sed)
        kinds.append(kind)

    def add_galaxy(pos, re, flux, z, kind, q=None, pa=None, knots=0, ew=None, name="galaxy"):
        q = u(0.3, 1.0) if q is None else q
        pa = u(0, math.pi) if pa is None else pa
        if ew is None:
            ew = 0.0 if kind == "red" else logu(0.004, 0.03)
        disk = _norm(galaxy_sed(z, kind, u(-0.2, 0.2), ew), 1.0)
        bulge = _norm(galaxy_sed(z, "red", u(-0.2, 0.2), 0.0), 1.0)
        fb = u(0.5, 0.8) if kind == "red" else u(0.1, 0.35)
        add(pos, _cov(0.30 * re, min(1.0, q + 0.3), pa), bulge * flux * fb * 0.6, "bulge")
        add(pos, _cov(0.95 * re, q, pa), disk * flux * (1 - fb), "disk")
        add(pos, _cov(1.9 * re, q, pa), bulge * flux * fb * 0.4, "halo")
        knot_sed = _norm(galaxy_sed(z, "blue", -0.4, 4.0 * max(ew, 0.01)), 1.0)
        c, s = math.cos(pa), math.sin(pa)
        for j in range(knots):
            if name == "spiral":
                arm = j % 2
                t = 0.6 + 3.2 * (j // 2) / max(1, knots // 2) + u(-0.08, 0.08)
                rad = 0.35 * re * math.exp(0.42 * t)
                phi = t + arm * math.pi
                a, b = rad * math.cos(phi), rad * math.sin(phi) * q
            else:
                a, b = u(-1, 1) * 1.3 * re, u(-1, 1) * 1.3 * re * q
            kp = (pos[0] + c * a - s * b, pos[1] + s * a + c * b)
            add(kp, _cov(logu(0.02, 0.07), 1.0, 0.0), knot_sed * flux * logu(0.004, 0.02), "knot")
        meta.append(dict(name=name, pos=pos, re=re, flux=flux, z=z, kind=kind, ew=ew))

    # diffuse light: a blue filament and broad red envelopes
    cirrus = _norm(LAM**-1.5, 1.0)
    old = _norm(galaxy_sed(0.3, "red", 0.0, 0.0), 1.0)
    n_fil = cfg["n_filament"]
    for j in range(n_fil):
        t = (j + 0.5) / n_fil
        x = -half * 0.95 + 1.9 * half * t
        y = 0.55 * half * math.sin(2.4 * t + 0.7) + 0.25 * half
        ang = math.atan2(0.55 * half * 2.4 * math.cos(2.4 * t + 0.7), 1.9 * half)
        add((x, y), _cov(0.16 * half, 0.22, ang), cirrus * 6.0 * half**2 / 256 * u(0.6, 1.4), "diffuse")
    add((-0.5 * half, -0.55 * half), _cov(0.45 * half, 0.7, 0.6), old * 14.0 * half**2 / 256, "diffuse")
    add((0.55 * half, 0.5 * half), _cov(0.6 * half, 0.8, 2.0), old * 10.0 * half**2 / 256, "diffuse")

    # showcase spiral inside both the deep and the IFU footprints (H-alpha at 0.715 um)
    sx, sy = cfg["showcase_pos"]
    add_galaxy((sx, sy), cfg["showcase_re"], 260.0, 0.09, "blue", q=0.72, pa=0.5, knots=cfg["showcase_knots"],
               ew=0.012, name="spiral")

    # forced line emitters (H-alpha or [OIII] inside the held-out medium band)
    for pos, z in cfg["forced_emitters"]:
        add_galaxy(pos, logu(0.25, 0.6), logu(15, 50), z, "blue", ew=logu(0.02, 0.04), knots=2, name="emitter")

    for _ in range(cfg["n_galaxies"]):
        pos = (u(-0.94, 0.94) * half, u(-0.94, 0.94) * half)
        kind = "red" if u(0, 1) < 0.35 else "blue"
        z = min(3.2, logu(0.15, 3.2))
        re = logu(0.12, 1.4) / (1.0 + 0.3 * z)
        add_galaxy(pos, re, logu(0.4, 120.0), z, kind, knots=(3 if (kind == "blue" and re > 0.45) else 0))

    for _ in range(cfg["n_stars"]):
        pos = (u(-0.94, 0.94) * half, u(-0.94, 0.94) * half)
        temp, flux = logu(3000, 9500), logu(0.3, 90.0)
        add(pos, _cov(0.004, 1.0, 0.0), _norm(star_sed(temp), flux), "star")
        meta.append(dict(name="star", pos=pos, re=0.0, flux=flux, z=0.0, kind="star", ew=0.0, temp=temp))

    return Sky(torch.stack(mus), torch.stack(covs), torch.stack(seds), kinds, meta)


# --------------------------------------------------------------------------
# exposures
# --------------------------------------------------------------------------
@dataclass
class Exposure:
    """C co-registered channels on one detector grid with one Gaussian PSF."""

    name: str
    instrument: str
    header: dict
    shape: tuple[int, int]
    pix: float  # arcsec
    psf_sigma: float  # arcsec
    bands: list[Band]
    noise: Tensor  # (C,) per-pixel sigma, surface-brightness units
    heldout: bool = False
    data: Tensor | None = None  # (C, H, W)
    truth: Tensor | None = None  # (C, H, W) noiseless
    train: Tensor | None = None  # (H, W) bool; False = validation pixel

    @property
    def n_channels(self) -> int:
        return len(self.bands)

    def sky_of_pixels(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        ra, dec = WCS(self.header).pixel_to_world(x, y)
        return tan_forward(ra.to(DT), dec.to(DT))

    def pixel_centers(self) -> tuple[Tensor, Tensor]:
        h, w = self.shape
        yy, xx = torch.meshgrid(torch.arange(h, dtype=DT), torch.arange(w, dtype=DT), indexing="ij")
        return self.sky_of_pixels(xx, yy)

    def corners(self) -> tuple[Tensor, Tensor]:
        h, w = self.shape
        x = torch.tensor([-0.5, w - 0.5, w - 0.5, -0.5], dtype=DT)
        y = torch.tensor([-0.5, -0.5, h - 0.5, h - 0.5], dtype=DT)
        return self.sky_of_pixels(x, y)


def tan_header(shape: tuple[int, int], pix: float, center: tuple[float, float], rot_deg: float,
               dither: tuple[float, float] = (0.0, 0.0)) -> dict:
    h, w = shape
    ra, dec = tan_inverse(*center)
    t = rot_deg * DEG
    s = pix / 3600.0
    return {
        "NAXIS": 2, "NAXIS1": w, "NAXIS2": h,
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
        "CRPIX1": 0.5 * (w + 1) + dither[0], "CRPIX2": 0.5 * (h + 1) + dither[1],
        "CRVAL1": ra, "CRVAL2": dec,
        "CD1_1": -s * math.cos(t), "CD1_2": s * math.sin(t),
        "CD2_1": s * math.sin(t), "CD2_2": s * math.cos(t),
    }


def sb_noise(depth5: float, pix: float, psf_sigma: float) -> float:
    """Per-pixel surface-brightness sigma for a 5-sigma point-source depth."""
    return depth5 / 5.0 / (pix * math.sqrt(4 * math.pi) * math.hypot(psf_sigma, pix / math.sqrt(12)))


def make_exposures(cfg: dict) -> list[Exposure]:
    half = cfg["half"]
    out: list[Exposure] = []

    def n_pix(extent: float, pix: float) -> int:
        return int(math.ceil(extent / pix / 2.0) * 2)

    def add(name, inst, extent, pix, fwhm, bands, depth, center=(0.0, 0.0), rot=0.0, dither=(0.0, 0.0),
            heldout=False):
        n = n_pix(extent, pix)
        sig = fwhm / FWHM
        noise = torch.tensor([sb_noise(d, pix, sig) for d in depth], dtype=DT)
        out.append(Exposure(name, inst, tan_header((n, n), pix, center, rot, dither), (n, n), pix, sig,
                            bands, noise, heldout))

    full = 2 * half
    # low-resolution spectro-imager (SPHEREx-like, scaled): many channels, coarse pixels
    edges = torch.logspace(math.log10(0.75), math.log10(2.30), cfg["n_spx"] + 1).tolist()
    spx = [gaussian_band(f"spx{j:02d}", 0.5 * (a + b), 1.15 * (b - a)) for j, (a, b) in
           enumerate(zip(edges[:-1], edges[1:]))]
    add("SPX", "SPX", full, 1.6, 3.2, spx, [40.0] * len(spx), rot=10.0)

    # ground-based optical imaging, three dithers per band; the third r dither is held out
    ground = (("g", 0.40, 0.55, 0.95), ("r", 0.55, 0.69, 0.85), ("i", 0.69, 0.82, 0.78), ("z", 0.82, 0.92, 0.72))
    dithers = ((0.0, (0.0, 0.0)), (1.3, (0.37, -0.21)), (-2.1, (-0.44, 0.31)))
    for bname, lo, hi, fwhm in ground:
        for d, (rot, dth) in enumerate(dithers):
            add(f"GND-{bname}-{d}", "GND", full + 1.6, 0.2, fwhm, [tophat(bname, lo, hi)], [3.0], rot=rot,
                dither=dth, heldout=(bname == "r" and d == 2))

    # wide space imaging: one broad visible band at 0.1", three NIR bands at 0.3"
    for d, dth in enumerate(((0.0, 0.0), (0.5, 0.5))):
        add(f"VIS-{d}", "VIS", full + 1.0, 0.1, 0.17, [tophat("VIS", 0.55, 0.90)], [1.2], rot=-4.0, dither=dth)
        for bname, lo, hi, fwhm in (("Y", 0.95, 1.21, 0.40), ("J", 1.17, 1.57, 0.42), ("H", 1.52, 2.02, 0.45)):
            add(f"NIR-{bname}-{d}", "NIR", full + 1.2, 0.3, fwhm, [tophat(bname, lo, hi)], [2.5], rot=-4.0,
                dither=dth)

    # deep, small-footprint space imaging (NIRCam-like)
    for bname, lo, hi, fwhm in (("F090W", 0.80, 1.00, 0.045), ("F150W", 1.33, 1.67, 0.055),
                                ("F200W", 1.75, 2.25, 0.066)):
        for d, dth in enumerate(((0.0, 0.0), (0.5, 0.5))):
            add(f"NRC-{bname}-{d}", "NRC", cfg["nrc_extent"], 0.031, fwhm, [tophat(bname, lo, hi)], [0.12],
                center=cfg["nrc_center"], rot=25.0, dither=dth)

    # integral-field spectrograph: fine spectral channels, seeing-limited
    n_ifu = cfg["n_ifu"]
    centers = torch.linspace(0.48, 0.93, n_ifu).tolist()
    step = centers[1] - centers[0]
    ifu = [gaussian_band(f"ifu{j:02d}", c, step) for j, c in enumerate(centers)]
    add("IFU", "IFU", cfg["ifu_extent"], 0.3, 0.8, ifu, [25.0] * n_ifu, center=cfg["ifu_center"], rot=-8.0)

    # ---- held-out views: never used in any fit ----
    add("HST-F606W", "HST", cfg["hst_extent"], 0.05, 0.085, [tophat("F606W", 0.47, 0.70)], [0.5],
        center=cfg["hst_center"], rot=-35.0, heldout=True)
    add("GND-MB720", "MB", full + 1.6, 0.2, 0.70, [tophat("MB720", 0.70, 0.74)], [4.0], rot=3.0,
        dither=(0.2, 0.1), heldout=True)
    return out


def render_truth(sky: Sky, exp: Exposure, supersample: int = 5) -> Tensor:
    """Noiseless (C, H, W) image: PSF-convolved truth averaged over each pixel."""
    h, w = exp.shape
    s = supersample
    sub = (torch.arange(s, dtype=DT) + 0.5) / s - 0.5
    ys = (torch.arange(h, dtype=DT)[:, None] + sub[None, :]).reshape(-1)
    xs = (torch.arange(w, dtype=DT)[:, None] + sub[None, :]).reshape(-1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xi, eta = exp.sky_of_pixels(xx, yy)
    weights = torch.stack([band_average(sky.sed, b) for b in exp.bands])  # (C, K)
    img = torch.zeros(exp.n_channels, h * s, w * s, dtype=DT)
    # affine pixel <- sky map, used only to bound each component's footprint
    cxi, ceta = exp.sky_of_pixels(torch.tensor([0.0, 1.0, 0.0], dtype=DT), torch.tensor([0.0, 0.0, 1.0], dtype=DT))
    m = torch.stack([torch.stack([cxi[1] - cxi[0], cxi[2] - cxi[0]]), torch.stack([ceta[1] - ceta[0], ceta[2] - ceta[0]])])
    minv = torch.linalg.inv(m)
    eye = torch.eye(2, dtype=DT) * exp.psf_sigma**2
    for k in range(sky.mu.shape[0]):
        c = sky.cov[k] + eye
        rad = 6.5 * math.sqrt(float(torch.linalg.eigvalsh(c)[-1])) / exp.pix + 1.0
        p = minv @ (sky.mu[k] - torch.stack([cxi[0], ceta[0]]))
        x0, x1 = int(math.floor((float(p[0]) - rad + 0.5) * s)), int(math.ceil((float(p[0]) + rad + 0.5) * s))
        y0, y1 = int(math.floor((float(p[1]) - rad + 0.5) * s)), int(math.ceil((float(p[1]) + rad + 0.5) * s))
        x0, x1, y0, y1 = max(x0, 0), min(x1, w * s), max(y0, 0), min(y1, h * s)
        if x1 <= x0 or y1 <= y0:
            continue
        det = c[0, 0] * c[1, 1] - c[0, 1] ** 2
        dx = xi[y0:y1, x0:x1] - sky.mu[k, 0]
        dy = eta[y0:y1, x0:x1] - sky.mu[k, 1]
        q = (c[1, 1] * dx**2 - 2 * c[0, 1] * dx * dy + c[0, 0] * dy**2) / det
        prof = torch.exp(-0.5 * q) / (2 * math.pi * torch.sqrt(det))
        img[:, y0:y1, x0:x1] += weights[:, k, None, None] * prof
    return img.reshape(exp.n_channels, h, s, w, s).mean((2, 4))


def observe(sky: Sky, exposures: list[Exposure], seed: int = 5, val_fraction: float = 0.1) -> None:
    g = torch.Generator().manual_seed(seed)
    for exp in exposures:
        exp.truth = render_truth(sky, exp)
        exp.data = exp.truth + exp.noise[:, None, None] * torch.randn(exp.truth.shape, generator=g, dtype=DT)
        exp.train = torch.rand(exp.shape, generator=g) >= val_fraction


CONFIGS = {
    # full problem: 32" field, 0.031" to 1.6" pixels, 0.4 to 2.3 micron
    "full": dict(half=16.0, n_filament=7, n_galaxies=80, n_stars=28, n_spx=20, n_ifu=60,
                 showcase_pos=(0.9, -0.9), showcase_re=2.2, showcase_knots=44,
                 nrc_center=(3.0, -2.5), nrc_extent=6.2, ifu_center=(-3.5, 3.0), ifu_extent=10.8,
                 hst_center=(1.5, -1.0), hst_extent=15.0,
                 forced_emitters=(((-10.0, -9.0), 0.085), ((9.5, 9.0), 0.10), ((-11.0, 10.5), 0.44),
                                  ((11.0, -10.0), 0.435), ((-6.0, 5.5), 0.095), ((-1.5, 6.0), 0.44))),
    # development problem: 9.6" field, same instruments, minutes to solve
    "small": dict(half=4.8, n_filament=3, n_galaxies=10, n_stars=4, n_spx=12, n_ifu=30,
                  showcase_pos=(0.4, -0.4), showcase_re=0.9, showcase_knots=14,
                  nrc_center=(1.2, -1.0), nrc_extent=2.6, ifu_center=(-1.2, 1.0), ifu_extent=4.2,
                  hst_center=(0.6, -0.4), hst_extent=5.0,
                  forced_emitters=(((-3.3, -3.0), 0.085), ((3.2, 3.1), 0.44), ((-2.0, 1.8), 0.095))),
}


def build(name: str) -> tuple[dict, Sky, list[Exposure]]:
    cfg = dict(CONFIGS[name], name=name)
    sky = make_sky(cfg)
    exposures = make_exposures(cfg)
    observe(sky, exposures)
    return cfg, sky, exposures
