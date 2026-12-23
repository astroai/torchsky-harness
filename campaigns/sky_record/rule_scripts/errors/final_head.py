"""The stated error of the final sky over one native pixel (2 x 2 cells): the variance that the last solve leaves by formula, times exp(r), with r from what the rule
saw there (its finest hidden layer) and from what the solve did.  The sky itself does not change."""

import torch, torch.nn as nn, torch.nn.functional as F


class FinalHead(nn.Module):
    def __init__(s, C=32, H=48, E=3):
        super().__init__()
        s.a = nn.Linear(C + 10 + E, H)
        s.b = nn.Linear(H, H)
        s.o = nn.Linear(H, 1)
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.o.bias)

    def forward(s, scal, hid, desc):
        """scal (7,N): the final sky, the rule's sky and variance, the weight in the cells and over the blur, the variance left by formula, the scatter within the pixel; hid (C,N); desc (E,) or (E,N)"""
        Z, S, V, W, Ws, vl, rough = scal
        Wp = W.clamp(min=0) + 0.02
        Wb = Ws.clamp(min=0) + 0.02
        vl = vl.clamp(min=1e-7)
        V = V.clamp(min=1e-7)
        ref = vl + (0.005 * Z) ** 2
        x = torch.stack(
            [
                torch.asinh(Z * Wb.sqrt()),
                torch.asinh(Z),
                torch.log(vl * Wb) / 3,
                torch.log(Wb) / 2,
                torch.log(Wp / Wb) / 2,
                torch.log(vl) / 3,
                torch.log1p((0.005 * Z) ** 2 / vl) / 2,
                torch.log(V / vl) / 2,
                torch.asinh((Z - S) / ref.sqrt()),
                torch.log1p(rough.clamp(min=0) / ref) / 3,
            ],
            -1,
        )
        d = desc.expand(len(x), -1) if desc.dim() == 1 else desc.T
        return ref * torch.exp(
            5
            * torch.tanh(
                s.o(F.gelu(s.b(F.gelu(s.a(torch.cat([x, hid.T.float(), d], -1))))))[
                    :, 0
                ]
                / 5
            )
        )
