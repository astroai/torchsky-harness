"""Checks of the learned rule that hold for any weights, so that they need no training.

Run from the torchsky checkout: ``pixi run -e test -- pytest -q <this file>``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from rule import Band, Learned, Rule, describe
from sky_record import Around, gather, infer
from test_sky_record import BAND, GRID, ROUND, blurred, observe, sources

KNOWN = {"F277W": Band(2.79, 0.10, 0.010), "F444W": Band(4.42, 0.15, 0.012), "F160W": Band(1.54, 0.16, 0.003)}


def any_rule(seed: int = 0) -> Rule:
    torch.manual_seed(seed)
    rule = Rule(width=8)
    with torch.no_grad():
        for p in rule.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return rule


def test_the_order_of_the_bands_does_not_matter():
    rule, bands, turn = any_rule(), list(KNOWN.values()), [2, 0, 1]
    weight = torch.rand(1, 3, 32, 32) * 4
    data = weight * torch.randn(1, 3, 32, 32)
    a, _ = rule(data, weight, *describe(bands), levels=4)
    b, _ = rule(data[:, turn], weight[:, turn], *describe([bands[i] for i in turn]), levels=4)
    assert torch.allclose(a[:, turn], b, atol=0.02 * float(a.detach().abs().max()))


def test_strong_data_win_over_the_prior():
    rule, truth = any_rule(1), torch.randn(1, 2, 32, 32)
    weight = torch.full_like(truth, 1e6)
    _, found = rule(weight * truth, weight, *describe(list(KNOWN.values())[:2]), levels=4)
    level, mean, variance = found[-1]
    assert level == 0
    assert torch.allclose(mean, truth, atol=2e-2)
    assert 0 < float(variance.detach().min()) and float(variance.detach().max()) < 2e-6


def test_a_rule_and_the_exact_solve_are_two_calls():
    exposures = observe(blurred(ROUND, *sources(20)), ROUND, n=3)
    first = infer(gather(exposures, GRID, order=2), Learned(any_rule(2), KNOWN, levels=5))
    assert first.mean.shape == (1, 1, *GRID.shape) and bool((first.variance > 0).all())
    sky = infer(gather(exposures, GRID, sky=first), Around(first))
    assert sky.bands == (BAND,) and bool(sky.mean.isfinite().all())
    record = gather(exposures, GRID)
    assert record.chi2(sky) < record.chi2(first)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
