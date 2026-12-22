import sys
from common import *


def dep4(x, y, vals, n, o=4):
    mm = o // 2 - 1
    xf = torch.floor(x)
    yf = torch.floor(y)
    wx = lag_weights(x - xf, o)
    wy = lag_weights(y - yf, o)
    xf = xf.long() - mm
    yf = yf.long() - mm
    q = (xf >= 0) & (yf >= 0) & (xf + o <= n) & (yf + o <= n)
    xf, yf, wx, wy = xf[q], yf[q], wx[q], wy[q]
    vals = [v[q] for v in vals]
    out = [torch.zeros(n * n) for _ in vals]
    for i in range(o):
        for j in range(o):
            c = wy[:, i] * wx[:, j]
            idx = (yf + i) * n + xf + j
            for u, v in zip(out, vals):
                u.index_add_(0, idx, c * v)
    return [u.view(n, n) for u in out]
