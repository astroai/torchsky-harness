"""the fields, their maps and their training regions (never the strips that are scored)"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the maps and the trained rules


import sys, json

sys.path.append(HERE + "/..")
import numpy as np, torch, torch.nn.functional as F, tree4
from tree4 import describe, set_hst, Rule4, LAM, FWHM

set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
SIGMA = tree4.SIGMA
JW = ("F277W", "F356W", "F444W")
HST = ("F105W", "F125W", "F140W", "F160W")
FD = DATA + "fields/"
PRE = DATA + "colour/pre/"
REG = {
    "a": (140, 4200, 140, 4200),
    "b": (140, 2700, 140, 4200),
    "deep": (140, 1940, 400, 3900),
    "group": (960, 2360, 380, 4000),
}
BANDS = {
    "a": ("F277W", "F444W"),
    "b": HST + ("F277W", "F444W"),
    "deep": ("F277W", "F444W"),
    "group": ("F277W", "F444W"),
}  # F356W stays out of every training


def mpath(m, b, r=""):
    return (
        (
            DATA + f"smacs/maps/{r}{m}_{b}.npy"
            if b in JW
            else DATA + f"hst/maps/{r}{m}_{b}.npy"
        )
        if m in "ab"
        else f"{FD}{m}/maps/{r}b_{b}.npy"
    )


def rho(m, b):
    return 1.0 if m in "ab" else SIGMA[b] / json.load(open(f"{FD}{m}/sig_{b}.json"))


def summed(m, b, ks, box, ch):
    """sum over exposures ks (from 0) of channels ch, ch+1 on box (x0,x1,y0,y1), in the units of the first field"""
    x0, x1, y0, y1 = box
    M = np.load(mpath(m, b), mmap_mode="r")
    h = rho(m, b)
    q = sum(
        torch.nan_to_num(
            torch.from_numpy(
                np.array(M[k, ch : ch + 2, y0:y1, x0:x1]).astype(np.float32)
            ),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        for k in ks
    )
    q[0] *= h
    q[1] *= h * h
    return q


def nexp(m, b):
    return np.load(mpath(m, b), mmap_mode="r").shape[0]


def ref(m, b, box):
    x0, x1, y0, y1 = box
    return torch.nan_to_num(
        torch.from_numpy(
            np.array(np.load(mpath(m, b, "ref_"), mmap_mode="r")[y0:y1, x0:x1]).astype(
                np.float32
            )
        )
    ) / rho(m, b)


def alone(net, q, b, tile=512, mg=64):
    """the rule on one band alone: q (2,h,w) -> sky and stated variance"""
    dl = describe([b])
    h, w = q.shape[1:]
    S, V = torch.zeros(h, w), torch.zeros(h, w)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(w, x + tile + mg)
                p = q[:, y0:y1, x0:x1]
                H_, W_ = p.shape[-2:]
                p = F.pad(p, (0, (-W_) % 64, 0, (-H_) % 64))
                s, o = net(p[None, None, 0], p[None, None, 1], *dl, 7)
                s, v = s[0, 0, :H_, :W_], o[-1][2][0, 0, :H_, :W_]
                yy, xx = min(tile, h - y), min(tile, w - x)
                S[y : y + yy, x : x + xx] = s[
                    y - y0 : y - y0 + yy, x - x0 : x - x0 + xx
                ]
                V[y : y + yy, x : x + xx] = v[
                    y - y0 : y - y0 + yy, x - x0 : x - x0 + xx
                ]
    return S, V
