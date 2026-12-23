"""Compare continuous incident-sky representations on native detector visits."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import ndtr
from torch import Tensor, nn
from torch.nn import functional as F
from torchsky.map.operators.epsf import GaussianPixelResponse

from torchsky_harness.subject import identify_subject, sha256

DTYPE = torch.float64
HALF_SIZE = 4.5
CENTER_LIMIT = 4.0
MIN_WIDTH = 0.16
MAX_WIDTH = 1.9
BACKGROUND_STD = 0.35
NOISE_STD = 0.65
CAMERAS = {
    "A": (0.62, 1.0, (0.66, 0.55), (1.65, 1.22), 0.11, 14),
    "B": (0.77, 0.83, (0.57, 0.79), (1.31, 1.76), 0.17, 12),
}
COMPACT_SOURCES = (
    (270.0, -1.31, 0.88, 0.20, 0.24),
    (105.0, -0.67, 0.61, 0.19, 0.22),
    (155.0, 1.90, 1.24, 0.25, 0.19),
)


def tensor(value) -> Tensor:
    return torch.as_tensor(value, dtype=DTYPE)


def grid(n: int, half_size: float = HALF_SIZE) -> tuple[Tensor, float]:
    step = 2 * half_size / n
    centers = -half_size + (torch.arange(n, dtype=DTYPE) + 0.5) * step
    return torch.cartesian_prod(centers, centers), step**2


@dataclass(frozen=True)
class Visit:
    camera: str
    roll_deg: float
    dither: tuple[float, float]
    held: bool
    mask_seed: int

    @property
    def id(self) -> str:
        return f"{self.camera}:{self.mask_seed}"

    def design(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scale, _, _, _, _, side = CAMERAS[self.camera]
        angle = math.radians(self.roll_deg)
        cos, sin = math.cos(angle), math.sin(angle)
        sky_to_pixel = np.array([[cos, -sin], [sin, cos]]) / scale
        axis = np.arange(side) - (side - 1) / 2
        pixels = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(
            -1, 2
        )
        rng = np.random.default_rng(self.mask_seed)
        kept = rng.random(len(pixels)) >= 0.07
        return sky_to_pixel, pixels, kept


def native_matrix(visit: Visit, xy: Tensor, area: float) -> Tensor:
    """Map incident flux density at sky quadrature nodes to native pixel counts."""
    _, throughput, core, wing, wing_fraction, _ = CAMERAS[visit.camera]
    transform, pixels, kept = visit.design()
    source_pixels = xy @ tensor(transform).T + tensor(visit.dither)
    pixel_offsets = tensor(pixels[kept])[:, None, :] - source_pixels[None, :, :]
    core_response = GaussianPixelResponse(tensor(core))(pixel_offsets)
    wing_response = GaussianPixelResponse(tensor(wing))(pixel_offsets)
    return (throughput * area) * (
        (1 - wing_fraction) * core_response + wing_fraction * wing_response
    )


def oracle_native(visit: Visit, xy: np.ndarray, flux: np.ndarray) -> Tensor:
    """Generate truth in NumPy/SciPy using independent Gaussian CDF differences."""
    _, throughput, core, wing, wing_fraction, _ = CAMERAS[visit.camera]
    transform, pixels, kept = visit.design()
    u = xy[:, 0] * transform[0, 0] + xy[:, 1] * transform[0, 1] + visit.dither[0]
    v = xy[:, 0] * transform[1, 0] + xy[:, 1] * transform[1, 1] + visit.dither[1]

    def intervals(centers, source, scale):
        distance = centers[:, None] - source
        return ndtr((distance + 0.5) / scale) - ndtr((distance - 0.5) / scale)

    predictions = []
    for chunk in np.array_split(pixels[kept], 12):
        prediction = np.zeros(len(chunk))
        for weight, widths in ((1 - wing_fraction, core), (wing_fraction, wing)):
            fractions = intervals(chunk[:, 0], u, widths[0]) * intervals(
                chunk[:, 1], v, widths[1]
            )
            prediction += weight * (fractions @ flux)
        predictions.append(throughput * prediction)
    return tensor(np.concatenate(predictions))


def truth(family: str, xy: np.ndarray) -> np.ndarray:
    x, y = xy.T

    def gaussian(flux, mx, my, sx, sy):
        radius = ((x - mx) / sx) ** 2 + ((y - my) / sy) ** 2
        return flux / (2 * np.pi * sx * sy) * np.exp(-0.5 * radius)

    compact = sum(gaussian(*source) for source in COMPACT_SOURCES)
    halo = gaussian(230, 0.06, -0.81, 1.19, 0.77)
    if family == "gaussian_mixture":
        return compact + halo + gaussian(100, 1.33, -1.43, 0.62, 0.40)
    if family == "curved_filament":
        ridge = -1.72 + 0.30 * (x - 0.1) ** 2 + 0.13 * np.sin(2 * x)
        return (
            compact
            + halo
            + 90 * np.exp(-0.5 * (((y - ridge) / 0.21) ** 2 + ((x - 0.1) / 1.37) ** 2))
        )
    raise ValueError(f"unknown sky family {family!r}")


@dataclass
class Observation:
    visit: Visit
    operator: Tensor
    sky_counts: Tensor
    counts: Tensor
    blank: float


def observe(visit, operator, sky_counts, seed) -> Observation:
    rng = np.random.default_rng([seed, visit.mask_seed])
    pedestal = float(rng.uniform(3.0, 8.0))
    blank = float(rng.normal(pedestal, BACKGROUND_STD))
    counts = sky_counts + pedestal + tensor(rng.normal(0, NOISE_STD, len(sky_counts)))
    return Observation(visit, operator, sky_counts, counts, blank)


class ProfiledPixels:
    """Weighted native-pixel likelihood with an independent blank per visit."""

    def __init__(self, observations: list[Observation]):
        train = [
            observation for observation in observations if not observation.visit.held
        ]
        self.operator = torch.cat([o.operator for o in train]) / NOISE_STD
        self.data = torch.cat([o.counts - o.blank for o in train]) / NOISE_STD
        self.design = torch.block_diag(
            *[torch.ones((len(o.counts), 1), dtype=DTYPE) / NOISE_STD for o in train]
        )
        self.blank_precision = self.design.square().sum(dim=0) + BACKGROUND_STD**-2

    def pedestal(self, residual: Tensor) -> Tensor:
        return (self.design.T @ residual) / self.blank_precision

    def residual(self, density: Tensor) -> tuple[Tensor, Tensor]:
        residual = self.data - self.operator @ density
        offset = self.pedestal(residual)
        return residual - self.design @ offset, offset

    def objective(self, density: Tensor) -> Tensor:
        residual, offset = self.residual(density)
        return residual.square().sum() + (offset / BACKGROUND_STD).square().sum()


def unit_atoms(xy: Tensor, centers: Tensor, widths: Tensor) -> Tensor:
    standardized = (xy[:, None, :] - centers) / widths
    return torch.exp(-0.5 * standardized.square().sum(dim=-1)) / (
        (2 * math.pi) * widths.prod(dim=-1)
    )


@dataclass
class AtomBank:
    centers: Tensor
    widths: Tensor
    columns: Tensor
    curvature: Tensor

    @classmethod
    def build(cls, xy: Tensor, pixels: ProfiledPixels, side: int) -> AtomBank:
        axis = torch.linspace(-3.6, 3.6, side, dtype=DTYPE)
        positions = torch.cartesian_prod(axis, axis)
        widths = tensor([0.21, 0.43, 0.88, 1.37])
        centers = positions.repeat_interleave(len(widths), dim=0)
        scales = widths.repeat(len(positions)).unsqueeze(1).expand(-1, 2)
        columns = pixels.operator @ unit_atoms(xy, centers, scales)
        background_correlation = pixels.design.T @ columns
        curvature = columns.square().sum(dim=0) - (
            background_correlation.square() / pixels.blank_precision[:, None]
        ).sum(dim=0)
        return cls(centers, scales, columns, curvature)

    def propose(self, residual: Tensor) -> tuple[int, Tensor, Tensor]:
        correlation = (self.columns.T @ residual).clamp_min(0.0)
        gain = correlation.square() / self.curvature
        best = int(gain.argmax())
        return best, correlation[best] / self.curvature[best], gain[best]


@dataclass
class Fit:
    field: nn.Module
    train_chi2: float
    seconds: float
    details: dict

    def evaluate(self, xy: Tensor) -> Tensor:
        with torch.no_grad():
            return self.field(xy)


class GaussianSky(nn.Module):
    def __init__(self, raw: Tensor):
        super().__init__()
        self.raw = nn.Parameter(raw)

    def forward(self, xy: Tensor) -> Tensor:
        center = CENTER_LIMIT * self.raw[:, :2].tanh()
        width = MIN_WIDTH + (MAX_WIDTH - MIN_WIDTH) * self.raw[:, 2:4].sigmoid()
        flux = self.raw[:, 4].exp()
        return unit_atoms(xy, center, width) @ flux


def refine(field: nn.Module, xy: Tensor, pixels: ProfiledPixels, steps: int) -> None:
    optimizer = torch.optim.LBFGS(
        field.parameters(),
        max_iter=steps,
        history_size=15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = pixels.objective(field(xy)) / len(pixels.data)
        loss.backward()
        return loss

    optimizer.step(closure)


def fit_atoms(xy: Tensor, pixels: ProfiledPixels, bank: AtomBank, cap: int, steps: int):
    start = perf_counter()
    field = GaussianSky(xy.new_empty((0, 5)))
    with torch.no_grad():
        best = float(pixels.objective(field(xy)))
    history = []

    for _ in range(cap):
        with torch.no_grad():
            residual, _ = pixels.residual(field(xy))
            index, flux, gain = bank.propose(residual)
            if gain <= 0:
                break
            width_fraction = (bank.widths[index] - MIN_WIDTH) / (MAX_WIDTH - MIN_WIDTH)
            seed = torch.cat(
                (
                    (bank.centers[index] / CENTER_LIMIT).atanh(),
                    width_fraction.logit(),
                    flux.log()[None],
                )
            )
            raw = torch.cat((field.raw, seed[None, :]))
        trial = GaussianSky(raw)
        refine(trial, xy, pixels, steps)
        with torch.no_grad():
            score = float(pixels.objective(trial(xy)))
        if not score < best:
            break
        field, best = trial, score
        history.append({"one_amplitude_gain": float(gain), "refined_chi2": best})
    return Fit(field, best, perf_counter() - start, {"births": history})


class NeuralSky(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        frequencies = tensor([1.0, 2.0, 3.0, 5.0, 8.0])
        self.register_buffer("frequencies", frequencies)
        self.net = nn.Sequential(
            nn.Linear(2 + 4 * len(frequencies), width, dtype=DTYPE),
            nn.Tanh(),
            nn.Linear(width, width, dtype=DTYPE),
            nn.Tanh(),
            nn.Linear(width, 1, dtype=DTYPE),
        )
        nn.init.constant_(self.net[-1].bias, -2.3)

    def forward(self, xy: Tensor) -> Tensor:
        xy = xy / HALF_SIZE
        phase = math.pi * xy[:, :, None] * self.frequencies
        features = torch.cat(
            (xy, phase.sin().flatten(1), phase.cos().flatten(1)), dim=1
        )
        return 60 * F.softplus(self.net(features).squeeze(-1))


def fit_neural(xy, pixels, seed, width, adam_steps, refine_steps) -> Fit:
    start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        field = NeuralSky(width)
    optimizer = torch.optim.Adam(field.parameters(), lr=0.01)
    for _ in range(adam_steps):
        optimizer.zero_grad()
        loss = pixels.objective(field(xy)) / len(pixels.data)
        loss.backward()
        optimizer.step()
    refine(field, xy, pixels, refine_steps)
    with torch.no_grad():
        chi2 = float(pixels.objective(field(xy)))
    return Fit(field, chi2, perf_counter() - start, {"initialization_seed": seed})


def flux_metrics(xy, area, predicted, reference):
    """Fractional error of total flux and fixed, smooth incident apertures."""
    apertures = [
        torch.ones_like(reference),
        torch.exp(-0.5 * ((xy - tensor([-1.0, 0.75])) / 0.65).square().sum(dim=1)),
        torch.exp(
            -0.5
            * ((xy - tensor([0.15, -1.60])) / tensor([1.4, 0.38])).square().sum(dim=1)
        ),
    ]
    names = ("total", "compact_pair", "diffuse_strip")
    metrics = {}
    for name, aperture in zip(names, apertures, strict=True):
        estimate = float(area * (aperture @ predicted))
        known = float(area * (aperture @ reference))
        metrics[name] = {
            "truth": known,
            "estimate": estimate,
            "fractional_error": estimate / known - 1,
        }
    return metrics


def score(
    fit,
    observations,
    fit_xy,
    held_xy,
    held_operators,
    score_xy,
    score_area,
    truth_density,
):
    fit_density = fit.evaluate(fit_xy)
    held_density = fit.evaluate(held_xy)
    held = {}
    for o in observations:
        if not o.visit.held:
            continue
        prediction = held_operators[o.visit.id] @ held_density
        coarse_prediction = o.operator @ fit_density
        error = prediction - o.sky_counts
        held[o.visit.id] = {
            "valid_pixels": len(prediction),
            "sky_relative_l2": float(error.norm() / o.sky_counts.norm()),
            "sky_rmse_over_noise": float(error.square().mean().sqrt() / NOISE_STD),
            "quadrature_max_abs_over_noise": float(
                (prediction - coarse_prediction).abs().max() / NOISE_STD
            ),
            "observed_rmse_over_noise": float(
                (prediction + o.blank - o.counts).square().mean().sqrt() / NOISE_STD
            ),
        }
    score_density = fit.evaluate(score_xy)
    return {
        "train_profiled_chi2": fit.train_chi2,
        "seconds_fit": fit.seconds,
        "parameters": sum(p.numel() for p in fit.field.parameters()),
        "held": held,
        "incident_relative_l2": float(
            (score_density - truth_density).norm() / truth_density.norm()
        ),
        "incident_flux": flux_metrics(
            score_xy, score_area, score_density, truth_density
        ),
        **fit.details,
    }


def truth_response(family, visits, n):
    xy, area = grid(n)
    xy_np = xy.numpy()
    density = truth(family, xy_np)
    return (
        xy,
        area,
        tensor(density),
        [oracle_native(v, xy_np, area * density) for v in visits],
    )


def run(protocol: dict) -> dict:
    torch.set_num_threads(protocol["cpu_threads"])
    visits = [Visit(**row) for row in protocol["visits"]]
    fit_xy, fit_area = grid(protocol["fit_grid_side"])
    held_xy, held_area = grid(protocol["oracle_check_grid_side"])
    operators = [native_matrix(v, fit_xy, fit_area) for v in visits]
    held_operators = {
        v.id: native_matrix(v, held_xy, held_area) for v in visits if v.held
    }
    rows, numerical = [], {}
    bank = None
    bank_seconds = None
    for family in protocol["families"]:
        score_xy, score_area, density, native = truth_response(
            family, visits, protocol["oracle_grid_side"]
        )
        *_, oracle_check = truth_response(
            family, visits, protocol["oracle_check_grid_side"]
        )
        known_fit_density = tensor(truth(family, fit_xy.numpy()))
        numerical[family] = {
            v.id: {
                "oracle_check_max_abs_over_noise": float(
                    (check - target).abs().max() / NOISE_STD
                ),
                "fit_quadrature_max_abs_over_noise": float(
                    (operator @ known_fit_density - target).abs().max() / NOISE_STD
                ),
            }
            for v, operator, target, check in zip(
                visits, operators, native, oracle_check, strict=True
            )
        }
        for seed in protocol["noise_seeds"]:
            observations = [
                observe(v, matrix, target, seed)
                for v, matrix, target in zip(visits, operators, native, strict=True)
            ]
            pixels = ProfiledPixels(observations)
            if bank is None:
                start = perf_counter()
                bank = AtomBank.build(
                    fit_xy, pixels, protocol["gaussian"]["proposal_grid_side"]
                )
                bank_seconds = perf_counter() - start
            common = (
                observations,
                fit_xy,
                held_xy,
                held_operators,
                score_xy,
                score_area,
                density,
            )
            gaussian = fit_atoms(
                fit_xy,
                pixels,
                bank,
                protocol["gaussian"]["cap"],
                protocol["gaussian"]["refine_steps"],
            )
            neural = fit_neural(
                fit_xy,
                pixels,
                protocol["neural_seed_offset"] + seed,
                **protocol["neural"],
            )
            rows.append(
                {
                    "family": family,
                    "noise_seed": seed,
                    "training_native_pixels": len(pixels.data),
                    "gaussian": score(gaussian, *common),
                    "neural": score(neural, *common),
                }
            )
    return {
        "protocol": protocol,
        "numerical_check": numerical,
        "atom_bank_seconds": bank_seconds,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    results = run(json.loads(args.protocol.read_text()))
    results.update(
        torchsky_subject=identify_subject(),
        torch_version=torch.__version__,
        source_sha256=sha256(Path(__file__)),
        protocol_sha256=sha256(args.protocol),
    )
    with args.json_out.open("x") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
