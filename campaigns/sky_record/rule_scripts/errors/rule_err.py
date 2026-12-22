"""The rule with a head that states its error: V_out = (V + (0.03 S)^2) exp(r), with r from the finest hidden layer.  The sky itself does not change."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))


import sys, math

sys.path.append(HERE + "/..")
import torch, torch.nn as nn, torch.nn.functional as F
import tree4
from tree4 import Rule4, down, up, box


class Head(nn.Module):
    def __init__(s, C=32, H=32, E=3):
        super().__init__()
        s.a = nn.Conv2d(C + 6 + E, H, 1)
        s.b = nn.Conv2d(H, H, 1)
        s.o = nn.Conv2d(H, 1, 1)
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.o.bias)

    def forward(s, z, S, V, W, desc):
        """z (nB,C,h,w), the rest (n,B,h,w), desc (B,E) -> stated variance (n,B,h,w)"""
        n, B, h, w = S.shape
        Wp = W + 0.02
        rt = Wp.sqrt()
        ref = (V + (0.03 * S) ** 2).clamp(min=1e-7)
        x = torch.stack(
            [
                torch.asinh(S * rt),
                torch.asinh(S),
                torch.log(V.clamp(min=1e-7) * Wp) / 3,
                torch.log(Wp) / 2,
                torch.log(V.clamp(min=1e-7)) / 3,
                torch.log1p((0.03 * S) ** 2 / V.clamp(min=1e-7)) / 2,
            ],
            2,
        ).view(n * B, 6, h, w)
        d = (
            desc[None, :, :, None, None]
            .expand(n, B, desc.shape[1], h, w)
            .reshape(n * B, -1, h, w)
        )
        o = s.o(F.gelu(s.b(F.gelu(s.a(torch.cat([z.float(), x, d], 1)))))).view(
            n, B, h, w
        )
        return ref * torch.exp(4 * torch.tanh(o / 4))


def trunk(net, D, W, desc, lsig, J=7):
    """Rule4.forward, also returning the finest hidden layer"""
    c = net.context(desc, lsig)
    Ds, Ws = [D], [W]
    for j in range(J - 1):
        Ds.append(down(Ds[-1]))
        Ws.append(down(Ws[-1]))
    n, B, h, w = Ds[-1].shape
    sup = torch.zeros_like(Ds[-1])
    hid = torch.zeros(n * B, net.C, h, w, dtype=torch.bfloat16)
    outs = []
    for j in range(J - 1, -1, -1):
        if j < J - 1:
            sup, hid = up(sup), up(hid)
        sup, hid, V = net.step(sup, hid, Ds[j], Ws[j], j, c)
        outs.append((j, sup, V))
    return sup + F.conv2d(sup, c["ker"], padding=3, groups=B), outs, hid


class RuleE(Rule4):
    """drop-in for tree4.Rule4 in the scoring scripts: the last level's variance is the head's"""

    head = None

    def forward(s, D, W, desc, lsig, J=7):
        S, outs, z = trunk(s, D, W, desc, lsig, J)
        if RuleE.head is None:
            return S, outs
        j, sup, V = outs[-1]
        return S, outs[:-1] + [(j, sup, RuleE.head(z, S, V, W, desc))]
