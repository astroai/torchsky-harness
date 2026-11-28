"""Rest-Frame Spectral Latents (F1), Attenuation Path Depth, and SPHEREx LVF Bandpass Engine (Test 3).

Implements onesky.md §2.2 (F1), §2.3 (F4/F6), and §2.10 conventions:
- Common rest-frame spectral latents s_k(ln lambda_0) >= 0 as a non-negative Gaussian comb
  spanning broad continua and narrow line elements (differing only by width d_j).
- Exact analytical shift ln(1+z_n) and velocity spread sigma_{z,n} convolution in ln(lambda).
- Common attenuation curve a(ln lambda_0) >= 0 normalized over the observed rest-wavelength
  domain D_rest (min = 0, mean = 1 per §2.10).
- Exact v7 path depth tau_n^{path}(ln lambda):
    tau_n * a(ln lambda - ln(1+z_n))
    + T_0(r_n) * a(ln lambda)                        [observer layer, signed, zero area mean]
    + sum_{z' < z_n} T(r_n, z') * a(ln lambda - ln(1+z')) * d ln(1+z')  [strictly z' < z_n!]
- Arriving-light normalization Z_{nk} inside observed wavelength domain D so weights w_{nk}
  measure arriving photons inside D (never extrapolating unobserved wavelengths or unattenuated flux).
- Smooth bandpass & SPHEREx Linear Variable Filter (LVF) pixel-varying bandpass integrator
  S_{nk}(band_i) = int G_i(lambda) s_{nk}(ln lambda) d ln lambda, differentiable w.r.t.
  (z_n, sigma_{z,n}, tau_n, T_0, T, s_{kj}, a).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class BandpassSet:
    """Collection of instrument bandpasses / SPHEREx LVF channels on a shared ln(lambda) grid."""

    ln_lam: (
        torch.Tensor
    )  # (L,) log(lambda_um) quadrature grid spanning observed domain D
    d_ln_lam: torch.Tensor  # (L,) trapezoidal integration weights
    trans: (
        torch.Tensor
    )  # (C, L) non-negative bandpass transmission G_c(lambda) (normalized or raw)
    names: list[str]

    @property
    def n_channels(self) -> int:
        return int(self.trans.shape[0])

    @property
    def domain_ln_lam(self) -> tuple[float, float]:
        return float(self.ln_lam[0].item()), float(self.ln_lam[-1].item())


def make_spherex_lvf_bandpasses(
    *,
    lam_min_um: float = 0.75,
    lam_max_um: float = 5.0,
    n_channels: int = 102,
    resolving_power: float = 41.0,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> BandpassSet:
    """Construct a realistic SPHEREx-like 102-channel R=41 LVF bandpass set covering 0.75-5.0 um."""
    dev = torch.device(device)
    ln_min = math.log(lam_min_um)
    ln_max = math.log(lam_max_um)
    ln_grid = torch.linspace(ln_min, ln_max, n_grid, device=dev, dtype=dtype)
    dl = (ln_max - ln_min) / max(n_grid - 1, 1)
    d_ln = torch.full((n_grid,), dl, device=dev, dtype=dtype)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5

    centers = torch.linspace(
        ln_min + 0.01, ln_max - 0.01, n_channels, device=dev, dtype=dtype
    )
    # Gaussian LVF profile with FWHM = 1 / R in ln(lambda) -> sigma = 1 / (2.35482 * R)
    sig_ln = 1.0 / (2.354820045 * resolving_power)
    diff = ln_grid[None, :] - centers[:, None]
    raw = torch.exp(-0.5 * (diff / sig_ln) ** 2)
    # Normalize each channel to unit integral in d ln(lambda) so flat spectrum gives 1
    norms = (raw * d_ln[None, :]).sum(dim=1, keepdim=True).clamp(min=1e-30)
    trans = raw / norms
    names = [f"SPX_{i:03d}_{math.exp(float(c)):.3f}um" for i, c in enumerate(centers)]
    return BandpassSet(ln_lam=ln_grid, d_ln_lam=d_ln, trans=trans, names=names)


def make_broadband_filter_set(
    band_edges_um: list[tuple[str, float, float]],
    *,
    n_grid: int = 1024,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> BandpassSet:
    """Construct smooth top-hat broad-band imaging filters (e.g., JWST NIRCam F090W..F444W)."""
    dev = torch.device(device)
    lam_lo = min(a for _, a, _ in band_edges_um) * 0.92
    lam_hi = max(b for _, _, b in band_edges_um) * 1.08
    ln_grid = torch.linspace(
        math.log(lam_lo), math.log(lam_hi), n_grid, device=dev, dtype=dtype
    )
    dl = (math.log(lam_hi) - math.log(lam_lo)) / max(n_grid - 1, 1)
    d_ln = torch.full((n_grid,), dl, device=dev, dtype=dtype)
    d_ln[0] *= 0.5
    d_ln[-1] *= 0.5

    rows = []
    names = []
    for nm, a_um, b_um in band_edges_um:
        la, lb = math.log(a_um), math.log(b_um)
        edge = 0.015 * (lb - la)
        t = torch.sigmoid((ln_grid - la) / edge) * torch.sigmoid((lb - ln_grid) / edge)
        t = t / (t * d_ln).sum().clamp(min=1e-30)
        rows.append(t)
        names.append(nm)
    return BandpassSet(
        ln_lam=ln_grid, d_ln_lam=d_ln, trans=torch.stack(rows, dim=0), names=names
    )


class RestFrameSpectralModel(torch.nn.Module):
    """Differentiable rest-frame Gaussian-comb latents + common attenuation curve (onesky.md §2.2 F1)."""

    def __init__(
        self,
        n_latents: int,
        comb_centers_ln: torch.Tensor,  # (J,) rest ln(lambda_0 [um]) centers
        comb_widths_ln: torch.Tensor,  # (J,) rest widths d_j in ln(lambda_0)
        atten_knots_ln: torch.Tensor
        | None = None,  # (M_a,) rest ln(lambda_0) knots for curve a
        *,
        init_latent_logits: torch.Tensor | None = None,
        init_atten_raw: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.K = int(n_latents)
        self.register_buffer(
            "comb_centers", comb_centers_ln.to(device=dev, dtype=dtype)
        )
        self.register_buffer("comb_widths", comb_widths_ln.to(device=dev, dtype=dtype))
        self.J = int(comb_centers_ln.numel())

        if init_latent_logits is None:
            logits = torch.zeros((self.K, self.J), device=dev, dtype=dtype)
        else:
            logits = init_latent_logits.to(device=dev, dtype=dtype).clone()
        self.latent_logits = torch.nn.Parameter(logits)

        if atten_knots_ln is None:
            atten_knots_ln = torch.linspace(
                float(comb_centers_ln.min().item()) - 0.5,
                float(comb_centers_ln.max().item()) + 0.5,
                32,
                device=dev,
                dtype=dtype,
            )
        self.register_buffer("atten_knots", atten_knots_ln.to(device=dev, dtype=dtype))
        if init_atten_raw is None:
            # Smooth power-law-like start a(lam) ~ lam^-1.3 (just a start, not a constraint!)
            raw_a = torch.exp(-1.3 * self.atten_knots)
            raw_a = raw_a - raw_a.min() + 0.05
            init_atten_raw = torch.log(torch.expm1(raw_a).clamp(min=1e-6))
        self.atten_raw = torch.nn.Parameter(
            init_atten_raw.to(device=dev, dtype=dtype).clone()
        )

    def latent_comb_weights(self) -> torch.Tensor:
        """Non-negative comb weights s_{kj} >= 0 summing to 1 per latent k."""
        return F.softmax(self.latent_logits, dim=-1)  # (K, J)

    def eval_attenuation_curve(
        self,
        ln_lam0: torch.Tensor,
        *,
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate common attenuation curve a(ln lambda_0) >= 0 normalized over observed rest wavelengths.

        Section 2.10 convention: min(a) == 0 and mean(a) == 1 over `ref_rest_ln_grid`
        (or over `atten_knots` if omitted) — never tied to a fixed 0.55 um wavelength!
        """
        a_knots = F.softplus(self.atten_raw)
        # Linear interpolation on uniform knot grid
        k0 = self.atten_knots[0]
        k1 = self.atten_knots[-1]
        M = self.atten_knots.numel()

        def _interp(x: torch.Tensor) -> torch.Tensor:
            t = ((x - k0) / (k1 - k0).clamp(min=1e-12) * (M - 1)).clamp(
                0.0, float(M - 1) - 1e-9
            )
            i0 = torch.floor(t).long()
            i1 = (i0 + 1).clamp(max=M - 1)
            frac = t - i0.to(x.dtype)
            return a_knots[i0] * (1.0 - frac) + a_knots[i1] * frac

        ref_g = self.atten_knots if ref_rest_ln_grid is None else ref_rest_ln_grid
        a_ref = _interp(ref_g)
        a_min = a_ref.min()
        a_mean = (a_ref - a_min).mean().clamp(min=1e-12)
        val = (_interp(ln_lam0) - a_min).clamp(min=0.0) / a_mean
        return val

    def path_optical_depth(
        self,
        ln_lam: torch.Tensor,  # (L,)
        z_atom: torch.Tensor,  # (N,) signed redshift z_n > -1
        tau_atom: torch.Tensor,  # (N,) >= 0 intrinsic depth
        *,
        T0_observer: torch.Tensor
        | None = None,  # (N,) signed observer layer (zero area mean!)
        fg_z_layers: torch.Tensor
        | None = None,  # (Z_fg,) foreground layer redshifts z'
        fg_T_layers: torch.Tensor
        | None = None,  # (N, Z_fg) >= 0 foreground depth * d ln(1+z')
        ref_rest_ln_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact v7 path optical depth tau_n^{path}(ln lambda) (onesky.md §2.2).

        Strictly separates signed observer layer T_0(r_n) from foreground layers at strictly
        smaller shift (z' < z_n), so blue-shifted atoms (z_n < 0) NEVER suffer negative-depth
        amplification and foreground ordering is invariant to relabelling the zero of redshift!
        """
        N = z_atom.shape[0]
        L = ln_lam.shape[0]
        shift_n = torch.log1p(z_atom.clamp(min=-0.99))  # (N,)
        # 1. Intrinsic depth at atom's own redshift
        rest_n = ln_lam[None, :] - shift_n[:, None]  # (N, L)
        tau_path = tau_atom.clamp(min=0.0)[:, None] * self.eval_attenuation_curve(
            rest_n, ref_rest_ln_grid=ref_rest_ln_grid
        )

        # 2. Observer layer T_0(r_n) * a(ln lambda) (signed, zero area mean per §2.10)
        if T0_observer is not None:
            a_obs = self.eval_attenuation_curve(
                ln_lam, ref_rest_ln_grid=ref_rest_ln_grid
            )  # (L,)
            tau_path = tau_path + T0_observer[:, None] * a_obs[None, :]

        # 3. Foreground-in-shift integral strictly over z' < z_n (negative shifts included!)
        if (
            fg_z_layers is not None
            and fg_T_layers is not None
            and fg_z_layers.numel() > 0
        ):
            shift_fg = torch.log1p(fg_z_layers.clamp(min=-0.99))  # (Z_fg,)
            # Indicator: layer z' lies in front of atom n iff shift_fg < shift_n strictly!
            in_front = (shift_fg[None, :] < shift_n[:, None]).to(
                ln_lam.dtype
            )  # (N, Z_fg)
            rest_fg = ln_lam[None, :] - shift_fg[:, None]  # (Z_fg, L)
            a_fg = self.eval_attenuation_curve(
                rest_fg, ref_rest_ln_grid=ref_rest_ln_grid
            )  # (Z_fg, L)
            eff_T = fg_T_layers.clamp(min=0.0) * in_front  # (N, Z_fg)
            tau_path = tau_path + eff_T @ a_fg

        assert tau_path.shape == (N, L)
        return tau_path

    def normalized_observed_spectra(
        self,
        bandpasses: BandpassSet,
        z_atom: torch.Tensor,  # (N,)
        sigma_z: torch.Tensor | None = None,  # (N,) >= 0 velocity spread in ln(lambda)
        tau_atom: torch.Tensor | None = None,  # (N,) >= 0
        *,
        T0_observer: torch.Tensor | None = None,
        fg_z_layers: torch.Tensor | None = None,
        fg_T_layers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute arriving-light-normalized spectra s_{nk}(ln lambda) (N, K, L) and Z_{nk} (N, K).

        Every s_{nk} satisfies int_D s_{nk}(ln lambda) d ln lambda == 1.0 identically!
        """
        ln_lam = bandpasses.ln_lam  # (L,)
        d_ln = bandpasses.d_ln_lam  # (L,)
        if sigma_z is None:
            sigma_z = torch.zeros_like(z_atom)
        if tau_atom is None:
            tau_atom = torch.zeros_like(z_atom)

        shift_n = torch.log1p(z_atom.clamp(min=-0.99))  # (N,)
        # Exact closed-form shift & Gaussian spread on the rest-frame comb:
        # center_{n,j} = comb_centers[j] + shift_n[n]
        # var_{n,j}    = comb_widths[j]^2 + sigma_z[n]^2
        mu_nj = self.comb_centers[None, :] + shift_n[:, None]  # (N, J)
        var_nj = (self.comb_widths[None, :] ** 2) + (sigma_z[:, None] ** 2)  # (N, J)
        inv_std = torch.rsqrt(var_nj.clamp(min=1e-12))
        diff = ln_lam[None, None, :] - mu_nj[:, :, None]  # (N, J, L)
        gauss = (inv_std[:, :, None] / math.sqrt(2.0 * math.pi)) * torch.exp(
            -0.5 * (diff * inv_std[:, :, None]) ** 2
        )  # (N, J, L)

        s_kj = self.latent_comb_weights()  # (K, J)
        raw_nkl = torch.einsum("kj,njl->nkl", s_kj, gauss)  # (N, K, L)

        # Reference rest-wavelength range observed by this dataset for §2.10 curve normalization
        ref_rest = torch.linspace(
            float(ln_lam[0].item() - shift_n.max().item()),
            float(ln_lam[-1].item() - shift_n.min().item()),
            64,
            device=ln_lam.device,
            dtype=ln_lam.dtype,
        )
        tau_path = self.path_optical_depth(
            ln_lam,
            z_atom,
            tau_atom,
            T0_observer=T0_observer,
            fg_z_layers=fg_z_layers,
            fg_T_layers=fg_T_layers,
            ref_rest_ln_grid=ref_rest,
        )  # (N, L)
        att_nkl = raw_nkl * torch.exp(-tau_path)[:, None, :]  # (N, K, L)
        Z_nk = (att_nkl * d_ln[None, None, :]).sum(dim=-1).clamp(min=1e-30)  # (N, K)
        s_nk = att_nkl / Z_nk[:, :, None]
        return s_nk, Z_nk

    def channel_response(
        self,
        bandpasses: BandpassSet,
        z_atom: torch.Tensor,
        sigma_z: torch.Tensor | None = None,
        tau_atom: torch.Tensor | None = None,
        *,
        T0_observer: torch.Tensor | None = None,
        fg_z_layers: torch.Tensor | None = None,
        fg_T_layers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate s_{nk}(ln lambda) over every bandpass/LVF channel -> S_{n,k,c} (N, K, C)."""
        s_nk, _ = self.normalized_observed_spectra(
            bandpasses,
            z_atom,
            sigma_z,
            tau_atom,
            T0_observer=T0_observer,
            fg_z_layers=fg_z_layers,
            fg_T_layers=fg_T_layers,
        )
        # S_{n,k,c} = sum_l s_{nk}(l) * G_c(l) * d_ln_l
        return torch.einsum(
            "nkl,cl,l->nkc", s_nk, bandpasses.trans, bandpasses.d_ln_lam
        )


def fit_atom_redshift_and_weights(
    model: RestFrameSpectralModel,
    bandpasses: BandpassSet,
    y_obs: np.ndarray,  # (C,) observed channel fluxes for one atom
    var_obs: np.ndarray,  # (C,) channel variances
    *,
    z_grid: np.ndarray | None = None,
    n_polish: int = 20,
) -> dict[str, Any]:
    """Coarse-grid + gradient polish fit of (z_n, w_{nk} >= 0) against fixed common latents (F1)."""
    from scipy.optimize import nnls

    if z_grid is None:
        z_grid = np.linspace(-0.02, 2.0, 203)
    inv_sig = 1.0 / np.sqrt(np.maximum(var_obs, 1e-30))
    y_w = y_obs * inv_sig

    with torch.no_grad():
        zt = torch.as_tensor(
            z_grid, dtype=bandpasses.ln_lam.dtype, device=bandpasses.ln_lam.device
        )
        S_grid = model.channel_response(bandpasses, zt).cpu().numpy()  # (G, K, C)

    best_chi2 = float("inf")
    best_z = 0.0
    best_w = np.zeros(model.K, dtype=np.float64)
    for gi, zv in enumerate(z_grid):
        A = S_grid[gi].T * inv_sig[:, None]  # (C, K)
        w_hat, rnorm = nnls(A, y_w)
        c2 = float(rnorm * rnorm)
        if c2 < best_chi2:
            best_chi2 = c2
            best_z = float(zv)
            best_w = w_hat

    # Continuous differentiable polish of z_n holding w_hat (with alternating NNLS)
    z_param = torch.tensor([best_z], dtype=bandpasses.ln_lam.dtype, requires_grad=True)
    y_t = torch.as_tensor(y_obs, dtype=bandpasses.ln_lam.dtype)
    iv_t = torch.as_tensor(
        1.0 / np.maximum(var_obs, 1e-30), dtype=bandpasses.ln_lam.dtype
    )
    opt = torch.optim.Adam([z_param], lr=5e-3)
    w_t = torch.as_tensor(best_w, dtype=bandpasses.ln_lam.dtype)
    for step in range(n_polish):
        opt.zero_grad()
        S_z = model.channel_response(bandpasses, z_param)[0]  # (K, C)
        mu = w_t @ S_z
        loss = torch.sum(iv_t * (y_t - mu) ** 2)
        loss.backward()
        opt.step()
        if (step + 1) % 5 == 0:
            with torch.no_grad():
                A = (
                    model.channel_response(bandpasses, z_param)[0].cpu().numpy().T
                    * inv_sig[:, None]
                )
                best_w, rnorm = nnls(A, y_w)
                w_t = torch.as_tensor(best_w, dtype=bandpasses.ln_lam.dtype)
                best_chi2 = float(rnorm * rnorm)

    return {
        "z_hat": float(z_param.detach().item()),
        "w_hat": best_w,
        "chi2": best_chi2,
    }
