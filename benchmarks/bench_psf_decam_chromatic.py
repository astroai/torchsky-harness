"""Calibrate a spectral correction to DECam r ePSFs using g and i only for colour."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.continuous_response import NativeQuadratureResponseOp
from torchsky.spectrophotometry import Passband, synthetic_photometry

from benchmarks import prepare_psf_decam_colours as colours
from benchmarks.bench_psf_decam_residual_sky import repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import pair_rows, delta
from torchsky_harness.subject import identify_subject, sha256

MANIFEST = Path("campaigns/continuous_sky/protocol/in/psf_decam_passbands.json")
SNR = 5.0
SEED = 21371


def load_bands(root):
    bands = {}
    for k, curve in json.loads(MANIFEST.read_text())["curves"].items():
        p = root / curve["file"]
        if sha256(p) != curve["sha256"]:
            raise ValueError("passband changed")
        with p.open() as f:
            header = next(line for line in f if not line.startswith("#"))
            if header.strip() != "wavelength response":
                raise ValueError("unexpected curve")
            wave, throughput = tensor(np.loadtxt(f).T.copy())
        bands[k] = Passband(wave, throughput, name="decamDR1-" + k)
    return bands


def synthetic_colour(bands, slope):
    def mag(b):
        wave = b.wavelength
        f_lambda = 1e-16 * (wave / 6200) ** slope[:, None]
        return synthetic_photometry(
            wave, f_lambda, b, output="ab_mag", weighting="photon"
        ).value

    return mag(bands["g"]) - mag(bands["i"])


def slope_from_colour(bands, colour):
    """One continuum degree of freedom. No spectroscopic information is assumed."""
    left = torch.full_like(colour, -15.0)
    right = -left
    if not bool(
        (
            (synthetic_colour(bands, left) <= colour)
            & (synthetic_colour(bands, right) >= colour)
        ).all()
    ):
        raise ValueError("colour beyond continuum family")
    for _ in range(42):
        mid = (left + right) / 2
        below = synthetic_colour(bands, mid) < colour
        left, right = torch.where(below, mid, left), torch.where(below, right, mid)
    return (left + right) / 2


def spectral_weights(band, slope):
    """Exact reduction for linear-in-wavelength pixel fractions on the supplied grid."""
    wave = band.wavelength
    spectrum = (wave / 6200) ** slope[:, None]
    return photon_mix(band, spectrum, 2)


def photon_mix(band, spectrum, nodes):
    """Integrate the hat functions of a piecewise-linear response against detected photons."""
    wave = band.wavelength
    if nodes < 2 or spectrum.ndim != 2 or spectrum.shape[1] != len(wave):
        raise ValueError("need spectra on the passband grid and at least two knots")
    u = (nodes - 1) * (wave - wave[0]) / (wave[-1] - wave[0])
    taps = (
        1 - (u[None, :] - torch.arange(nodes, device=wave.device)[:, None]).abs()
    ).clamp_min(0)
    energy = synthetic_photometry(wave, spectrum, band).value
    powers = synthetic_photometry(
        wave, spectrum[:, None, :] * taps[None, :, :], band
    ).value
    mix = powers / energy[:, None]
    if not bool(((energy > 0).all() & torch.isfinite(mix).all() & (mix >= 0).all())):
        raise ValueError("invalid integrated spectral fraction")
    return mix


def estimate(raw, meta, bands):
    g, i = (tensor(raw[k]) for k in ("g", "i"))
    usable = (
        (g[:, 1] > 0)
        & (i[:, 1] > 0)
        & (g[:, 0] >= SNR * g[:, 1])
        & (i[:, 0] >= SNR * i[:, 1])
    )
    clear = torch.from_numpy(raw["g_clear"] & raw["i_clear"])
    held = torch.from_numpy(raw["held"])
    valid = usable & clear
    zp = meta["bands"]["g"]["zero_point"] - meta["bands"]["i"]["zero_point"]
    colour = g.new_zeros(len(g))
    colour[valid] = zp - 2.5 * torch.log10(g[valid, 0] / i[valid, 0])
    if not bool((valid & ~held).any()):
        raise ValueError("no independent calibration colours")
    colour[~valid] = colour[valid & ~held].median()
    slope = slope_from_colour(bands, colour)
    mix = spectral_weights(bands["r"], slope)
    return valid, colour, slope, mix


def spatial_modes(phase):
    """Smooth dipole, shear and radial terms acting on the pretrained ePSF."""
    xy = (colours.GRID.reshape(1, 441, 2) - phase[:, None, :]) / 3
    x, y = xy.unbind(-1)
    t = x * x + y * y
    q = t / (1 + t)
    return torch.stack(
        (
            x / (1 + t),
            y / (1 + t),
            (x * x - y * y) / (1 + t),
            2 * x * y / (1 + t),
            q,
            q * q,
        ),
        -1,
    )


def endpoints(logp, basis, theta):
    """Positive, unit-stamp-mass endpoints for a continuous chromatic response."""
    logits = logp[:, :, None] + basis @ theta
    return torch.softmax(logits, dim=1)


def integrate(logp, basis, theta, mix, kind, z):
    if kind == "colour":
        adjustment = basis @ theta
        return torch.softmax(
            logp + adjustment[:, :, 0] + z[:, None] * adjustment[:, :, 1], dim=1
        )
    points = endpoints(logp, basis, theta)
    if kind == "grey":
        return points[:, :, 0]
    return (points * mix[:, None, :]).sum(2)


def calibrate(logp, basis, mix, kind, z, y, w):
    """Profile the amplitude on each training stamp, then fit shared shape parameters."""
    count = {"grey": 1, "colour": 2, "spectral": mix.shape[1]}[kind]
    theta = logp.new_zeros((basis.shape[-1], count), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [theta],
        max_iter=55,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def loss():
        optimizer.zero_grad()
        p = integrate(logp, basis, theta, mix, kind, z)
        with torch.no_grad():
            effective = w
            for _ in range(3):
                f = (p * y * effective).sum(1) / (p.square() * effective).sum(1)
                r = (y - f[:, None] * p) * w.sqrt()
                effective = w * 3 / r.abs().clamp_min(3.0)
        r = (y - f[:, None] * p) * w.sqrt()
        cost = torch.nn.functional.huber_loss(
            r, torch.zeros_like(r), reduction="none", delta=3.0
        )
        value = (cost.sum(1) / (y.square() * w).sum(1)).mean()
        value.backward()
        return value

    optimizer.step(loss)
    if not torch.isfinite(theta).all():
        raise ValueError("invalid response")
    return theta.detach()


def direct_quadrature(band, spectrum, points):
    """Evaluate a single stellar response through the independent native operator."""
    wave = band.wavelength

    def kernel(detector_xy, source_xy, wavelength_angstrom, *, detector_footprint):
        x, y = (detector_xy.long() + 10).unbind(-1)
        nodes = points.shape[1]
        taps = points.reshape(21, 21, nodes)[y, x]
        u = (wavelength_angstrom - wave[0]) * (nodes - 1) / (wave[-1] - wave[0])
        return sum(
            taps[..., k] * (1 - (u - k).abs()).clamp_min(0) for k in range(nodes)
        )

    dx = torch.diff(wave)
    widths = (
        torch.nn.functional.pad(dx, (1, 0)) + torch.nn.functional.pad(dx, (0, 1))
    ) / 2
    op = NativeQuadratureResponseOp(
        response=kernel,
        source_xy=wave.new_zeros((1, 2)),
        detector_xy=colours.GRID.reshape(441, 2),
        source_measure=wave.new_ones(1),
        wavelength_angstrom=wave,
        wavelength_measure=widths,
        source_spectral_weight=band.throughput * wave,
        detector_chunk_size=441,
        wavelength_chunk_size=128,
    )
    pred = op.forward(spectrum[None, :])
    return pred / pred.sum()


def gather_stars(groups, profiles, raw):
    rows = []
    for held in (False, True):
        stamps = {k: dict(s, held=s["held"] == held) for k, s in groups.items()}
        pairs, idx = repeat.match(stamps)
        for label in ("first", "second"):
            np.testing.assert_array_equal(pairs[label], raw[label][raw["held"] == held])

        def gather(name):
            return pair_rows(
                stamps,
                idx,
                {
                    k: (profiles[k] if name == "psf" else s[name])[s["held"]]
                    for k, s in stamps.items()
                },
            )

        rows.append({k: gather(k) for k in ("xy", "mesh", "weight", "psf")})
    return {k: tensor(np.concatenate([r[k] for r in rows])) for k in rows[0]}


def calibrate_visit(data, j, held, valid, mix, colour, spectra, band):
    train = (~held) & valid
    xy = data["xy"][:, j]
    modes = spatial_modes(xy - xy.round())
    p = data["psf"][:, j].flatten(1)
    if not bool((p > 0).all()):
        raise ValueError("positive native calibration required")
    p = p / p.sum(1, keepdim=True)
    logp = p.log()
    y = data["mesh"][:, j].flatten(1)
    w = data["weight"][:, j].flatten(1)
    z = (colour - colour[train].mean()) / colour[train].std()
    fitted = {"mesh": p[held]}
    details = {}
    for kind in ("grey", "colour", "spectral"):
        theta = calibrate(
            logp[train], modes[train], mix[train], kind, z[train], y[train], w[train]
        )
        details[kind] = theta.tolist()
        fitted[kind] = integrate(
            logp[held], modes[held], theta, mix[held], kind, z[held]
        )
    # The permutation is a diagnostic. Preserve missing colours and use
    # the same reassignment in both visits.
    shuffled = mix[held].clone()
    good = valid[held]
    order = torch.randperm(
        int(good.sum()), generator=torch.Generator().manual_seed(SEED)
    )
    shuffled[good] = shuffled[good][order]
    fitted["permuted"] = integrate(
        logp[held], modes[held], theta, shuffled, "spectral", z[held]
    )
    checks = []
    for i in [int(colour[held].argmin()), int(colour[held].argmax())]:
        nodes = endpoints(logp[held][i : i + 1], modes[held][i : i + 1], theta)[0]
        exact = direct_quadrature(band, spectra[held][i], nodes)
        torch.testing.assert_close(exact, fitted["spectral"][i], atol=1e-12, rtol=1e-10)
        checks.append(float((exact - fitted["spectral"][i]).abs().max()))
    details.update(
        max_quadrature_error=max(checks),
        colour_mean=float(colour[train].mean()),
        colour_std=float(colour[train].std()),
    )
    return fitted, details


def evaluate(pred, images, w):
    scores = {}
    for arm, p in pred.items():
        design = scene(p.reshape(-1, 21, 21), True)
        y = images.reshape(-1, 441)
        wt = w.reshape(-1, 441)
        scalar = colours.cadence.original.solve(design[:, :, :1], y, wt)[:, 0]
        shape = colours.cadence.original.solve(design, y, wt)[:, 0]
        err = scalar[:, None] * design[:, :, 0] - y
        residual = (err.square() * wt).sum(1) / (y.square() * wt).sum(1)
        scores[arm] = dict(
            fixed=scalar.reshape(-1, 2).numpy(),
            shape=shape.reshape(-1, 2).numpy(),
            relative_sse=residual.reshape(-1, 2).numpy(),
        )
    return scores


def summarize(results, chips):
    stats = {}
    for arm, metrics in results.items():
        rms = metrics["relative_sse"] ** 0.5
        info = dict(
            pixel_relative_rms=float(np.mean(rms**2) ** 0.5),
            median_relative_rms=float(np.median(rms)),
        )
        for choice in ("fixed", "shape"):
            d = delta(metrics[choice])
            info[choice] = repeat._summary(d, chips)
            info[choice]["minus_grey"] = repeat._difference(
                d, delta(results["grey"][choice]), chips[:, 0]
            )
        stats[arm] = info
    return stats


def run(work, archive, cache, previous, colours_dir, filters, out):
    meta = json.loads((colours_dir / "metadata.json").read_text())
    if (
        sha256(colours_dir / "colours.json.gz") != meta["colours_sha256"]
        or sha256(Path(colours.__file__)) != meta["script_sha256"]
        or sha256(colours.MANIFEST) != meta["manifest_sha256"]
        or sha256(previous / "scores.json") != meta["parent_sha256"]
    ):
        raise ValueError("colour sample changed")
    raw = {
        k: np.asarray(v)
        for k, v in json.loads(
            gzip.decompress((colours_dir / "colours.json.gz").read_bytes())
        ).items()
    }
    groups, _, _, _, mesh, ref = colours.cadence.load(work, archive, cache, previous)
    data = gather_stars(groups, mesh, raw)
    bands = load_bands(filters)
    held = torch.from_numpy(raw["held"])
    valid, colour, slope, mix = estimate(raw, meta, bands)
    effective = mix @ bands["r"].wavelength[[0, -1]]
    print(
        "colour coverage",
        int((valid & ~held).sum()),
        int((valid & held).sum()),
        flush=True,
    )
    fits = []
    details = {}
    for j, v in enumerate(repeat.VISITS):
        calibrated, info = calibrate_visit(
            data,
            j,
            held,
            valid,
            mix,
            colour,
            (bands["r"].wavelength / 6200) ** slope[:, None],
            bands["r"],
        )
        fits.append(calibrated)
        details[v] = info
        print(v, info["max_quadrature_error"], flush=True)
    predictions = {k: torch.stack([f[k] for f in fits], 1) for k in fits[0]}
    results = evaluate(predictions, data["mesh"][held], data["weight"][held])
    np.testing.assert_allclose(
        results["mesh"]["shape"],
        ref["flux"]["mesh"]["torchsky_mesh"],
        rtol=1e-9,
        atol=1e-8,
    )
    chips = np.column_stack([raw[k][raw["held"], 0] for k in ("first", "second")])
    scores = summarize(results, chips)
    for k, info in scores.items():
        print(
            k,
            info["median_relative_rms"],
            info["fixed"]["rms_mag"],
            info["shape"]["rms_mag"],
            flush=True,
        )
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            valid=valid.tolist(),
            g_minus_i=colour.tolist(),
            slope=slope.tolist(),
            effective_angstrom=effective.tolist(),
            results={
                arm: {k: v.tolist() for k, v in m.items()} for arm, m in results.items()
            },
        ),
    )
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        filters_sha256=sha256(MANIFEST),
        colours_sha256=sha256(colours_dir / "metadata.json"),
        matched_sha256=digest,
        inputs={
            k: sha256(root / k)
            for k in (
                "spectrophotometry.py",
                "map/operators/continuous_response.py",
                "map/operators/stellar_photometry.py",
                "map/operators/epsf.py",
            )
        },
        independent_colour_snr=SNR,
        permutation_seed=SEED,
        training_valid=int((valid & ~held).sum()),
        test_valid=int((valid & held).sum()),
        valid_test_chips=int(len(np.unique(chips[valid[held].numpy(), 0]))),
        test_pairs=len(chips),
        effective_angstrom_quantiles=np.percentile(
            effective[held & valid], [5, 50, 95]
        ).tolist(),
        calibration=details,
        scores=scores,
        scope="Native r profiles on locked pairs, two r epochs, forced g/i proxy colour, power-law F_lambda, camera-average DR1 transmission, linear wavelength interpolation of calibrated endpoints. No calibrated stellar spectra, per-CCD throughput, proper-motion or neighbour model. Missing colours take the calibration median.",
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "filters", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--colours", dest="colours_dir", type=Path, required=True)
    run(**vars(parser.parse_args()))
