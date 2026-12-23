import glob, math, os, torch

DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the exposures, the maps and the trained rules
import torch.nn.functional as F

H = 0.032
NG = 4352
PT = DATA + "smacs/pt/"
BANDS = ["F277W", "F356W", "F444W"]
VIS = {"F277W": "02101", "F356W": "02103", "F444W": "02105"}


def path(b, mod, k):
    return f"{PT}jw02736001001_{VIS[b]}_{k:05d}_nrc{mod}long.pt"


def load(b, mod, k, mmap=True):
    return torch.load(path(b, mod, k), mmap=mmap)


def cic(X, Y, vals, ng):
    """adjoint of bilinear interpolation: vals (list of flat tensors) deposited on an ng x ng grid"""
    x0 = torch.floor(X)
    y0 = torch.floor(Y)
    fx = X - x0
    fy = Y - y0
    x0 = x0.long()
    y0 = y0.long()
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < ng - 1) & (y0 < ng - 1)
    x0, y0, fx, fy = x0[ok], y0[ok], fx[ok], fy[ok]
    out = []
    base = y0 * ng + x0
    ws = [((1 - fy) * (1 - fx), 0), ((1 - fy) * fx, 1), (fy * (1 - fx), ng), (fy * fx, ng + 1)]
    for v in vals:
        v = v[ok]
        o = torch.zeros(ng * ng, dtype=torch.float32)
        for w, s in ws:
            o.index_add_(0, base + s, (w * v).float())
        out.append(o.view(ng, ng))
    return out


def lag_weights(t, n):
    """Lagrange weights (N,n) at fractional t in [0,1) for nodes -(n/2-1)..n/2"""
    nodes = torch.arange(-(n // 2 - 1), n // 2 + 1, dtype=t.dtype)
    w = []
    for j in range(n):
        p = torch.ones_like(t)
        for k in range(n):
            if k != j:
                p = p * (t - nodes[k]) / (nodes[j] - nodes[k])
        w.append(p)
    return torch.stack(w, -1)


def gather(img, X, Y, n=6, chunk=400000):
    """img (C,h,w) read at flat positions by order-n Lagrange interpolation -> (C,N); outside -> 0"""
    C, h, w = img.shape
    N = X.numel()
    out = torch.zeros(C, N, dtype=img.dtype)
    m = n // 2 - 1
    flat = img.reshape(C, -1)
    for i in range(0, N, chunk):
        x, y = X[i : i + chunk], Y[i : i + chunk]
        x0 = torch.floor(x)
        y0 = torch.floor(y)
        wx = lag_weights(x - x0, n)
        wy = lag_weights(y - y0, n)
        x0 = x0.long() - m
        y0 = y0.long() - m
        ok = (x0 >= 0) & (y0 >= 0) & (x0 + n <= w) & (y0 + n <= h)
        x0 = x0.clamp(0, w - n)
        y0 = y0.clamp(0, h - n)
        r = torch.zeros(C, x.numel(), dtype=img.dtype)
        for a in range(n):
            row = torch.zeros_like(r)
            for b in range(n):
                row += flat[:, (y0 + a) * w + x0 + b] * wx[:, b]
            r += row * wy[:, a]
        out[:, i : i + chunk] = r * ok
    return out


def poly(X, Y, ng=NG):
    x = X / ng * 2 - 1
    y = Y / ng * 2 - 1
    return torch.stack([torch.ones_like(x), x, y, x * y, (3 * x * x - 1) / 2, (3 * y * y - 1) / 2], -1)
