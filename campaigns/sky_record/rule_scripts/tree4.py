"""One rule for every place, scale, band and telescope.

The same weights process each band's evidence.  What tells bands apart is a short description of the instrument (wavelength, sharpness, noise),
not weights of their own.  Bands talk through two channels that vanish when a band is alone: a pooled message that starts at zero, and common latent
factors in the prior.  So a single band is a special case of the network, and a further telescope can only add.

At each level of the tree the rule reads the innovation of the evidence and predicts a prior  s = m + U z + e  (z common to all bands), then the
update with the additive evidence (D, W) is exact and costs O(B R^2) per node."""

import math, torch, torch.nn as nn, torch.nn.functional as F

LAM = {
    "F105W": 1.0551,
    "F125W": 1.2486,
    "F140W": 1.3923,
    "F160W": 1.5369,
    "F277W": 2.786,
    "F356W": 3.563,
    "F444W": 4.421,
}
FWHM = {"F105W": 0.130, "F125W": 0.136, "F140W": 0.141, "F160W": 0.151, "F277W": 0.092, "F356W": 0.116, "F444W": 0.145}
PIX_SR = 0.1283 * 0.1213 * (math.pi / 180 / 3600) ** 2
E_S = {"F105W": None, "F125W": None, "F140W": None, "F160W": None}
FNU = {"F105W": 1.1424e-7, "F125W": 1.1776e-7, "F140W": 9.558e-8, "F160W": 1.5335e-7}
SIGMA = {"F277W": 0.0062, "F356W": 0.0061, "F444W": 0.0084}


def set_hst(d):
    for k, v in d.items():
        SIGMA[k] = v * FNU[k] / PIX_SR * 1e-6


def describe(bands):
    return torch.tensor(
        [[math.log(LAM[b] / 2.2) / 0.5, math.log(FWHM[b] / 0.12) / 0.2, math.log(SIGMA[b] / 0.01) / 0.7] for b in bands]
    ), torch.tensor([math.log(SIGMA[b]) for b in bands])


def down(x):
    return F.avg_pool2d(x, 2) * 4


def up(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def box(x):
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)


def mlp(i, h, o, scale=0.0):
    m = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, o))
    with torch.no_grad():
        m[2].weight.mul_(scale)
        m[2].bias.zero_()
    return m


class Rule4(nn.Module):
    def __init__(s, C=32, R=2, E=3, floor=0.05, talk=True):
        super().__init__()
        s.C, s.R, s.floor, s.talk = C, R, floor, talk
        s.inp = nn.Conv2d(6 + C, C, 3, padding=1)
        s.mid = nn.Conv2d(C, C, 3, padding=1)
        s.mid2 = nn.Conv2d(C, C, 3, padding=1)
        s.film = mlp(E, 32, 6 * C)
        s.val = nn.Conv2d(C, C, 1)
        s.gate = nn.Conv2d(C, C, 1)
        s.msg = nn.Conv2d(C, C, 1, bias=False)
        nn.init.zeros_(s.msg.weight)
        s.out = nn.Conv2d(C, R + 2, 1)
        nn.init.normal_(s.out.weight, std=0.01)
        nn.init.zeros_(s.out.bias)
        with torch.no_grad():
            s.out.bias[0] = 0.5
        s.pair = mlp(2 * E, 32, 1)
        s.one = mlp(E, 32, 13)  # scale coupling between bands; own scale, floor, last filter
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        u = torch.unique(r2)
        s.register_buffer("ring", torch.searchsorted(u, r2), persistent=False)
        s.nr = len(u)

    def context(s, desc, lsig):
        B = len(desc)
        f = s.film(desc).view(B, 3, 2, s.C, 1, 1)
        o = s.one(desc)
        p = s.pair(torch.cat([desc[:, None].expand(B, B, -1), desc[None].expand(B, B, -1)], -1))[..., 0]
        eye = torch.eye(B)
        mix = eye * (0.5 + o[:, 0:1]) + (1 - eye) * (
            -1.5 + p + (lsig[None] - lsig[:, None])
        )  # noise units of band c -> of band b
        ker = o[:, 3 : 3 + s.nr][:, s.ring].view(B, 1, 7, 7)
        return dict(B=B, film=f, mix=mix, lsup=-1.2 + o[:, 1], lfl=o[:, 2], ker=ker)

    def step(s, sup, h, D, W, level, c):
        n, B, H_, W_ = sup.shape
        Wp = W + 0.02
        r = D - W * sup
        rt = Wp.sqrt()
        inn = r / rt
        bw = box(Wp)
        exc = ((box(r * r / Wp) - 1) / bw).clamp(min=0)
        own = exc + (torch.exp(c["lsup"])[None, :, None, None] * sup.detach()) ** 2
        base = (
            torch.einsum("bc,nchw->nbhw", torch.exp(2 * c["mix"].clamp(max=4)), own.detach())
            + (s.floor * torch.exp(c["lfl"])[None, :, None, None]) ** 2
        ).sqrt()
        x = torch.stack(
            [
                torch.asinh(inn),
                torch.log(Wp),
                torch.asinh(sup * rt),
                torch.asinh(sup),
                torch.log(base * rt),
                torch.full_like(inn, 0.3 * level),
            ],
            2,
        ).view(n * B, 6, H_, W_)
        fl = c["film"].repeat(n, 1, 1, 1, 1, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = F.gelu(s.inp(torch.cat([x.to(torch.bfloat16), h], 1)) * (1 + fl[:, 0, 0]) + fl[:, 0, 1])
            z = z + F.gelu(s.mid(z) * (1 + fl[:, 1, 0]) + fl[:, 1, 1])
            q = z
            if s.talk and B > 1:
                p = (W / (W + 0.05)).view(n * B, 1, H_, W_)
                g = torch.sigmoid(s.gate(z)) * p
                v = (g * s.val(z)).view(n, B, s.C, H_, W_)
                g = g.view(n, B, s.C, H_, W_)
                q = z + s.msg(((v.sum(1, True) - v) / (0.1 + g.sum(1, True) - g)).view(n * B, s.C, H_, W_))
            z = z + F.gelu(s.mid2(q) * (1 + fl[:, 2, 0]) + fl[:, 2, 1])
            o = s.out(z)
        o = o.float().view(n, B, s.R + 2, H_, W_)
        sd = torch.exp(2.5 * torch.tanh(o[:, :, s.R] / 2.5)) * base
        m = sup + torch.tanh(o[:, :, s.R + 1]) * base
        L = sd * sd
        y = D - W * m
        q = 1 / (1 + W * L)
        G = W * q
        U1 = 2 * torch.tanh(o[:, :, 0]) * sd
        U2 = 2 * torch.tanh(o[:, :, 1]) * sd
        a = 1 + (U1 * G * U1).sum(1, True)
        b = (U1 * G * U2).sum(1, True)
        d = 1 + (U2 * G * U2).sum(1, True)
        det = a * d - b * b
        t1 = (U1 * q * y).sum(1, True)
        t2 = (U2 * q * y).sum(1, True)
        uz = (U1 * (d * t1 - b * t2) + U2 * (a * t2 - b * t1)) / det
        return m + uz + L * q * (y - W * uz), z, L * q + q * q * (d * U1 * U1 - 2 * b * U1 * U2 + a * U2 * U2) / det

    def forward(s, D, W, desc, lsig, J=7):
        c = s.context(desc, lsig)
        Ds, Ws = [D], [W]
        for j in range(J - 1):
            Ds.append(down(Ds[-1]))
            Ws.append(down(Ws[-1]))
        n, B, h, w = Ds[-1].shape
        sup = torch.zeros_like(Ds[-1])
        hid = torch.zeros(n * B, s.C, h, w, dtype=torch.bfloat16)
        outs = []
        for j in range(J - 1, -1, -1):
            if j < J - 1:
                sup, hid = up(sup), up(hid)
            sup, hid, V = s.step(sup, hid, Ds[j], Ws[j], j, c)
            outs.append((j, sup, V))
        return sup + F.conv2d(sup, c["ker"], padding=3, groups=B), outs
