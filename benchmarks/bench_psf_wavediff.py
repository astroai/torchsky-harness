"""Compare WaveDiff and torchsky on native broadband stars and known shear.

Run prepare, wavediff, torchsky and score in order. The two fits use different
Pixi environments and exchange only frozen NumPy arrays. The measured VIS
transmission is used with synthetic spectra and an independent pupil fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

SEED = 63351
SIZE = 21
Q = 3
PUPIL = 32
FFT_SIZE_AT_REFERENCE = 222
N_WAVELENGTHS = 11
NOISE = 0.00015  # Per-pixel noise in finite-stamp flux-normalized units.
WAVEFRONT_ARMS = ("torchsky_wavefront_physical", "torchsky_wavefront")
THROUGHPUT_URL = "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Euclid/VIS.vis"
PROTOCOL = {
    "pupil_samples_per_axis": PUPIL,
    "detector_stamp_size": SIZE,
    "integration_samples_per_detector_axis": Q,
    "fft_size_at_0_72_um": FFT_SIZE_AT_REFERENCE,
    "wavelength_nodes": N_WAVELENGTHS,
    "training_noise_per_normalized_pixel": NOISE,
    "throughput": THROUGHPUT_URL,
    "finite_stamp_normalization": "normalize each monochromatic crop before photon integration",
    "centers": "detector pixel centers",
    "synthetic_optical_model": "obscured pupil with spatially varying even and odd OPD",
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_throughput(path):
    root = ET.parse(path).getroot()
    filter_id = root.find(".//{*}PARAM[@name='filterID']")
    columns = root.findall(".//{*}TABLE/{*}FIELD")
    if (
        filter_id is None
        or filter_id.get("value") != "Euclid/VIS.vis"
        or [(c.get("name"), c.get("unit")) for c in columns]
        != [("Wavelength", "Angstrom"), ("Transmission", "")]
    ):
        raise ValueError(
            "expected SVO Euclid VIS wavelengths in Angstroms and dimensionless throughput"
        )
    rows = [
        [float(x.text) for x in row] for row in root.findall(".//{*}TABLEDATA/{*}TR")
    ]
    wave_angstrom, throughput = np.asarray(rows).T
    if not (
        np.isfinite(wave_angstrom).all()
        and len(wave_angstrom) >= 3
        and wave_angstrom[0] > 0
        and np.isfinite(throughput).all()
        and (throughput >= 0).all()
        and (throughput > 0).any()
        and np.all(np.diff(wave_angstrom) > 0)
    ):
        raise ValueError("invalid wavelength or throughput column")
    return wave_angstrom * 1e-4, throughput


def _spectra(wave, parameters):
    slope, depth = parameters.T[:, :, None]
    return (wave / 0.72) ** slope * (
        1 - depth * np.exp(-(((wave - 0.75) / 0.045) ** 2))
    )


def _pupil():
    axis = np.linspace(-1, 1, PUPIL)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    r = x**2 + y**2
    support = (r <= 1) & (r >= 0.26**2) & (abs(x) >= 0.035) & (abs(y) >= 0.035)
    return x, y, r, support.astype(np.float32)


def _intensity(field_xy, unpadded, wave_um, phase_size, perturbation=None):
    x, y, r, support = unpadded
    u, v = field_xy.T[:, :, None, None]
    # Micrometres of path error. The ripple is outside the fitted Zernike basis.
    opd = (
        (0.18 + 0.065 * u - 0.036 * v) * (r - 0.5)
        + (0.065 * v + 0.02) * (x**2 - y**2)
        + (0.06 * u * v + 0.035) * x * y
        + (0.07 + 0.03 * v**2) * (r**2 - r)
        + 0.028 * u * x * (r - 0.6)
        + (0.014 + 0.01 * u) * np.cos(6.5 * x + 2.3 * y)
    )
    if perturbation is not None:
        # This independent truth includes cubic field variation outside both
        # fitted quadratic fields. Coefficients are in micrometres.
        spatial = np.column_stack(
            (np.ones(len(u)), (u * v).ravel(), u.ravel() ** 3, v.ravel() ** 3)
        )
        pupil_modes = np.stack(
            (
                x * (x**2 - 3 * y**2),
                y * (3 * x**2 - y**2),
                np.sin(4 * x - 5 * y),
                r * x * y,
            )
        )
        opd += np.einsum("nf,fm,myx->nyx", spatial, perturbation, pupil_modes)
    field = support * np.exp(2j * np.pi * opd / wave_um)
    image = (
        abs(
            np.fft.fftshift(
                np.fft.fft2(field, s=(phase_size, phase_size)), axes=(-2, -1)
            )
        )
        ** 2
    )
    return image


def _pixels(fine):
    center = fine.shape[-1] // 2
    half = SIZE * Q // 2
    crop = fine[
        ..., center - half : center + half + 1, center - half : center + half + 1
    ]
    return crop.reshape(*crop.shape[:-2], SIZE, Q, SIZE, Q).sum((-3, -1))


def prepare(directory, throughput_path, *, seed=SEED, optics_seed=None):
    directory.mkdir(parents=True, exist_ok=False)
    tab_wave, throughput = read_throughput(throughput_path)
    nodes, measure = np.polynomial.legendre.leggauss(N_WAVELENGTHS)
    wave = tab_wave[0] + (tab_wave[-1] - tab_wave[0]) * (nodes + 1) / 2
    transmission = np.interp(wave, tab_wave, throughput)
    phase_size = (2 * np.rint(FFT_SIZE_AT_REFERENCE * wave / (2 * 0.72))).astype(int)
    if phase_size.min() < SIZE * Q:
        raise ValueError("diffraction grid smaller than detector footprint")
    rng = np.random.default_rng(seed)
    # Draw colour independently of field position.
    n_training, n_reserve = 96, 42
    n_total = n_training + n_reserve
    locations = rng.uniform(-0.91, 0.91, (n_total, 2))
    spectra = rng.uniform([-5.5, 0.0], [3.5, 0.65], (n_total, 2))
    weights = measure * transmission * _spectra(wave, spectra)
    weights /= weights.sum(-1, keepdims=True)
    pupil = _pupil()
    perturbation = None
    if optics_seed is not None:
        optical_rng = np.random.default_rng(optics_seed)
        perturbation = optical_rng.normal(0, 0.020, (4, 4))
    output = np.zeros((n_total, SIZE, SIZE))
    for q, (wavelength, fft_size) in enumerate(zip(wave, phase_size, strict=True)):
        native = _pixels(
            _intensity(locations, pupil, wavelength, fft_size, perturbation)
        )
        native /= native.sum((-2, -1), keepdims=True)
        output += native * weights[:, q, None, None]
    train = output[:n_training] + rng.normal(0, NOISE, (n_training, SIZE, SIZE))
    np.savez_compressed(
        directory / "input.npz",
        train=train.astype(np.float32),
        pupil=pupil[-1],
        positions=locations.astype(np.float32),
        weights=weights.astype(np.float32),
        wave_um=wave.astype(np.float32),
        phase_size=phase_size,
        spectra=spectra,
        **({"fixture_seed": np.asarray(seed, dtype=np.int64)} if seed != SEED else {}),
        **(
            {"optical_perturbation_um": perturbation}
            if perturbation is not None
            else {}
        ),
    )
    np.save(directory / "truth.npy", output[n_training:], allow_pickle=False)
    _write(
        directory / "protocol.json",
        {
            **PROTOCOL,
            "rng_seed": seed,
            **(
                {
                    "optics_seed": optics_seed,
                    "synthetic_optical_model": "obscured pupil with default OPD plus independent cubic field and higher pupil modes",
                }
                if perturbation is not None
                else {}
            ),
            "train": n_training,
            "reserved": n_reserve,
            "throughput_sha256": _sha(throughput_path),
            "input_sha256": _sha(directory / "input.npz"),
            "truth_sha256": _sha(directory / "truth.npy"),
            "wave_um": wave.tolist(),
            "phase_size": phase_size.tolist(),
        },
    )


def fit_wavediff(data, steps, *, projection_cycles=0):
    import tensorflow as tf
    from wf_psf.psf_models.models.psf_model_semiparametric import TFSemiParametricField
    from wf_psf.psf_models.tf_modules.tf_layers import TFBatchPolychromaticPSF

    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    model = TFSemiParametricField(
        SimpleNamespace(
            pupil_diameter=PUPIL,
            output_Q=Q,
            output_dim=SIZE,
            LP_filter_length=2,
            obscuration_rotation_angle=0,
            x_lims=[-1.0, 1.0],
            y_lims=[-1.0, 1.0],
            param_hparams=SimpleNamespace(
                random_seed=SEED,
                n_zernikes=15,
                d_max=2,
                l2_param=0.0,
                save_optim_history_param=False,
            ),
            nonparam_hparams=SimpleNamespace(
                d_max_nonparam=2,
                project_dd_features=False,
                reset_dd_features=False,
                save_optim_history_nonparam=False,
            ),
        ),
        SimpleNamespace(batch_size=12),
    )
    # Supply the known pupil of the fixture through the upstream layer.
    model.tf_batch_poly_PSF = TFBatchPolychromaticPSF(
        tf.constant(data["pupil"]), Q, SIZE
    )
    weights = data["weights"]
    packed = tf.constant(
        np.stack(
            [
                np.broadcast_to(data["phase_size"], weights.shape),
                np.broadcast_to(data["wave_um"], weights.shape),
                weights,
            ],
            -1,
        ),
        dtype=tf.float32,
    )
    xy = tf.constant(data["positions"])
    pixels = tf.constant(data["train"])
    rng = np.random.default_rng(SEED)
    batch_size = 12
    n_train = len(pixels)

    def train_phase(iterations, lr):
        optimizer = tf.keras.optimizers.Adam(lr)

        @tf.function
        def update(indices):
            with tf.GradientTape() as tape:
                predicted = model([tf.gather(xy, indices), tf.gather(packed, indices)])
                objective = tf.reduce_mean(
                    tf.square(predicted - tf.gather(pixels, indices))
                )
            params = model.trainable_variables
            optimizer.apply_gradients(
                zip(tape.gradient(objective, params), params, strict=True)
            )
            return objective

        for _ in range(iterations):
            loss = update(tf.constant(rng.choice(n_train, batch_size, replace=False)))
        return float(loss)

    if projection_cycles:
        model.obscurations = tf.cast(data["pupil"], model.obscurations.dtype)
        model.assign_coeff_matrix(tf.zeros_like(model.get_coeff_matrix()))
        model.set_nonzero_nonparam()
        model.set_trainable_layers(False, True)
        losses = []
        for cycle in range(projection_cycles):
            if cycle:
                model.tf_np_poly_opd.init_vars()
            losses.append(train_phase(steps, 0.0008))
            model.project_DD_features()
        training = {
            "training_mse": losses,
            "physical_updates": 0,
            "data_driven_updates": steps * projection_cycles,
            "projection_cycles": projection_cycles,
            "nonparametric_updates_per_cycle": steps,
        }
    else:
        model.set_zero_nonparam()
        model.set_trainable_layers(True, False)
        param = train_phase(steps, 0.004)
        model.set_nonzero_nonparam()
        model.set_trainable_layers(False, True)
        residual = train_phase(steps, 0.0008)
        training = {
            "training_mse": [param, residual],
            "physical_updates": steps,
            "data_driven_updates": steps,
        }
    predictions = np.concatenate(
        [
            model([xy[j : j + batch_size], packed[j : j + batch_size]]).numpy()
            for j in range(n_train, len(xy), batch_size)
        ]
    )
    src = Path(__import__("wf_psf").__file__)
    return predictions, {
        "source": str(src),
        "version": version("wf-psf"),
        "tensorflow": tf.__version__,
        **training,
    }


def fit_torchsky(data, steps):
    import torch
    from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
    from torchsky_harness.subject import identify_subject

    torch.manual_seed(SEED)
    model = EmpiricalNeuralPSF(
        knot_shape=(19, 19),
        oversampling=3,
        hidden_features=32,
        condition_features=3,
        wing_knot_shape=(7, 7),
        wing_knot_spacing=2.5,
        initial_wing_fraction=0.09,
    )
    xy, weights, wave, truth = (
        torch.from_numpy(data[name])
        for name in ("positions", "weights", "wave_um", "train")
    )
    axis = torch.arange(SIZE, dtype=torch.float32) - SIZE // 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((x.flatten(), y.flatten()), -1)
    wave = (wave - 0.72) / 0.2

    def predict(index):
        features = torch.cat(
            [
                xy[index, None].expand(-1, len(wave), -1),
                wave[None, :, None].expand(len(index), -1, -1),
            ],
            -1,
        )
        mono = model(
            pixels,
            torch.zeros_like(features[..., None, :2]),
            condition=features[..., None, :],
        )
        mono = mono / mono.sum(-1, keepdim=True)
        return (mono * weights[index, :, None]).sum(1).reshape(-1, SIZE, SIZE)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.022)
    rng = np.random.default_rng(SEED)
    for _ in range(steps):
        ids = rng.choice(len(truth), 12, replace=False)
        mse = (predict(ids) - truth[ids]).square().mean()
        optimizer.zero_grad()
        mse.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = torch.cat(
            [predict(ids) for ids in np.array_split(np.arange(len(truth), len(xy)), 4)]
        ).numpy()
    subject = identify_subject()
    return predictions, {
        "source": subject["import_path"],
        "version": subject["version"],
        "subject": subject,
        "training_mse": float(mse.detach()),
        "updates": steps,
    }


def fit(
    directory,
    method,
    steps,
    *,
    polish_steps=0,
    staged_wavefront=False,
    projection_cycles=0,
):
    start = perf_counter()
    archive = directory / "input.npz"
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)
    if method in WAVEFRONT_ARMS:
        from benchmarks._psf_wavefront_fit import fit_wavefront

        fitted, meta = fit_wavefront(
            data,
            steps,
            pixel_samples=Q,
            stamp_size=SIZE,
            seed=SEED,
            residual=method == "torchsky_wavefront",
            polish_steps=polish_steps,
            staged=staged_wavefront,
        )
    elif method == "wavediff":
        fitted, meta = fit_wavediff(data, steps, projection_cycles=projection_cycles)
    else:
        fitted, meta = fit_torchsky(data, steps)
    if (
        fitted.shape != (len(data["positions"]) - len(data["train"]), SIZE, SIZE)
        or not np.isfinite(fitted).all()
    ):
        raise ValueError(f"{method} did not predict every reserved star")
    if (fitted < 0).any() or not np.allclose(
        fitted.sum((-2, -1)), 1, atol=2e-6, rtol=0
    ):
        raise ValueError(f"{method} broke the shared finite-stamp flux convention")
    result = directory / f"{method}.npy"
    np.save(result, fitted, allow_pickle=False)
    _write(
        directory / f"{method}.json",
        {
            **meta,
            "input_sha256": _sha(archive),
            "predictions_sha256": _sha(result),
            "wall_seconds": perf_counter() - start,
        },
    )


def galaxy_rings(data):
    """Generate matched pixelated rings after optical convolution and before read noise."""
    from scipy.signal import fftconvolve
    from benchmarks.bench_psf_weak_lensing import (
        GALAXY_FLUX,
        INTRINSIC_DISTORTION,
        NOISE_LEVELS,
        RING_ANGLES,
        SHEARS,
        _shear_matrix,
    )

    n_train = len(data["train"])
    positions = data["positions"][n_train:]
    rng = np.random.default_rng(int(data.get("fixture_seed", SEED)) + 1)
    n_rings = len(positions)
    angles = 2 * (rng.uniform(0, np.pi / 4, n_rings)[:, None] + RING_ANGLES)
    intrinsic_g = INTRINSIC_DISTORTION / (1 + np.sqrt(1 - INTRINSIC_DISTORTION**2))
    intrinsic = intrinsic_g * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    transform = _shear_matrix(SHEARS)[None, :, None] @ _shear_matrix(intrinsic)[:, None]
    sigma = rng.uniform(1.55, 2.05, n_rings)
    covariance = sigma[:, None, None, None, None] ** 2 * (
        transform @ transform.swapaxes(-1, -2)
    )
    fine_half = 44
    fine_axis = np.arange(-fine_half, fine_half + 1) / Q
    x, y = np.meshgrid(fine_axis, fine_axis)
    xy = np.stack((x, y), axis=-1)
    radius2 = np.einsum("abi,nskij,abj->nskab", xy, np.linalg.inv(covariance), xy)
    galaxy = np.exp(-0.5 * radius2)
    galaxy /= galaxy.sum((-2, -1), keepdims=True)
    native = np.zeros((n_rings, len(SHEARS), len(RING_ANGLES), SIZE, SIZE))
    for index, (wavelength, fft_size) in enumerate(
        zip(data["wave_um"], data["phase_size"], strict=True)
    ):
        image = _intensity(
            positions,
            _pupil(),
            wavelength,
            fft_size,
            data.get("optical_perturbation_um"),
        )
        norm = _pixels(image).sum((-2, -1), keepdims=True)
        center = fft_size // 2
        selection = slice(center - fine_half, center + fine_half + 1)
        optical = image[:, selection, selection] / norm
        convolved = fftconvolve(
            galaxy, optical[:, None, None], axes=(-2, -1), mode="same"
        )
        native += (
            _pixels(convolved)
            * data["weights"][n_train:, index, None, None, None, None]
        )
    noise = rng.normal(size=(n_rings, 1, len(RING_ANGLES), SIZE, SIZE))
    return np.stack(
        [GALAXY_FLUX * native + level * noise for level in NOISE_LEVELS.values()]
    )


def export_campaign(directory, data, truth, predictions, galsim):
    from benchmarks.bench_psf_weak_lensing import (
        CASE,
        GALAXY_FLUX,
        INTRINSIC_DISTORTION,
        NOISE_LEVELS,
        RESERVED_TRACK,
        RESPONSIVITY,
        RING_ANGLES,
        SHEARS,
        TRACK,
        Locations,
        _measure_shear,
        _save_reserved,
    )
    from benchmarks.score_psf_science import score_files

    n_train = len(data["train"])
    locations = (data["positions"][n_train:] + 1) * 48
    wavelength = data["weights"][n_train:] @ data["wave_um"]
    color = np.where(wavelength < np.median(wavelength), "blue", "red")
    observed = galaxy_rings(data)
    galaxy_hash = hashlib.sha256(observed.astype("<f8").tobytes()).digest()
    bin_edges = np.array([0, 12, 24, 40, 60, 85, 132.0])
    evaluation_protocol = directory / "evaluation_protocol.json"
    _write(
        evaluation_protocol,
        {
            "implementation_sha256": _sha(Path(__file__)),
            "stellar_protocol_sha256": _sha(directory / "protocol.json"),
            "galaxy_images_sha256": galaxy_hash.hex(),
            "rng_seed": int(data.get("fixture_seed", SEED)) + 1,
            "rings": len(locations),
            "reduced_shears": SHEARS.tolist(),
            "intrinsic_distortion": INTRINSIC_DISTORTION,
            "ring_angles_deg": np.rad2deg(RING_ANGLES).tolist(),
            "gaussian_sigma_px_range": [1.55, 2.05],
            "flux_electrons": GALAXY_FLUX,
            "sky_noise_electrons": NOISE_LEVELS,
            "estimator": "GalSim HSM REGAUSS at every designated position",
            "responsivity": RESPONSIVITY,
            "rho_separation_bin_edges_px": bin_edges.tolist(),
            "colour_split_weighted_wavelength_um": float(np.median(wavelength)),
        },
    )
    header = {
        "case": CASE,
        "track": TRACK,
        "input_sha256": hashlib.sha256(
            bytes.fromhex(_sha(directory / "input.npz")) + galaxy_hash
        ).hexdigest(),
        "split_sha256": hashlib.sha256(
            locations.astype("<f8").tobytes() + wavelength.astype("<f8").tobytes()
        ).hexdigest(),
        "protocol_sha256": _sha(evaluation_protocol),
    }
    indices = [
        (f"{noise}_{ring:03}_{shear}", n, ring, shear, f"{color[ring]}_{noise}")
        for n, noise in enumerate(NOISE_LEVELS)
        for ring in range(len(locations))
        for shear in range(len(SHEARS))
    ]
    _write(
        directory / "reference.json",
        {
            **header,
            "rows": {
                key: {
                    "g1": float(SHEARS[shear, 0]),
                    "g2": float(SHEARS[shear, 1]),
                    "block": f"ring_{ring:03}",
                    "stratum": stratum,
                }
                for key, _, ring, shear, stratum in indices
            },
        },
    )
    for method, (psfs, method_version, source) in {
        **predictions,
        "oracle": (truth, "independent-fft-v1", str(Path(__file__))),
    }.items():
        estimate = _measure_shear(galsim, observed, psfs)
        _write(
            directory / f"{method}_shear.json",
            {
                **header,
                "tool": "torchsky" if method in WAVEFRONT_ARMS else method,
                "model_variant": method,
                "version": method_version,
                "source": source,
                "rows": {
                    key: {
                        "g1": float(estimate[n, ring, shear, 0]),
                        "g2": float(estimate[n, ring, shear, 1]),
                    }
                    for key, n, ring, shear, _ in indices
                },
            },
        )
    _save_reserved(
        directory,
        header,
        galsim,
        Locations(locations, wavelength),
        predictions,
        truth_psfs=truth,
        bin_edges=bin_edges,
        torchsky_variants=WAVEFRONT_ARMS,
    )
    for subject_arm in ("torchsky", *WAVEFRONT_ARMS):
        if subject_arm not in predictions:
            continue
        manifest = (
            "runs.json" if subject_arm == "torchsky" else f"runs_{subject_arm}.json"
        )
        _write(
            directory / manifest,
            {
                "batches": [
                    {
                        "case": CASE,
                        "track": TRACK,
                        "reference": "reference.json",
                        "subject": f"{subject_arm}_shear.json",
                        "comparators": {"wavediff": "wavediff_shear.json"},
                    },
                    {
                        "case": CASE,
                        "track": RESERVED_TRACK,
                        "reference": "reference_reserved.json",
                        "subject": f"{subject_arm}_reserved.json",
                        "comparators": {"wavediff": "wavediff_reserved.json"},
                    },
                ]
            },
        )
    for peer in ("wavediff", "oracle"):
        result = score_files(
            directory / "reference.json",
            directory / "torchsky_shear.json",
            directory / f"{peer}_shear.json",
            peer,
        )
        _write(directory / f"shear_score_{peer}.json", result)
    for method in WAVEFRONT_ARMS:
        if method in predictions:
            result = score_files(
                directory / "reference.json",
                directory / f"{method}_shear.json",
                directory / "wavediff_shear.json",
                "wavediff",
            )
            _write(directory / f"shear_score_{method}.json", result)


def score(directory):
    import galsim
    from benchmarks.bench_psf_weak_lensing import _adaptive_shapes

    protocol = json.loads((directory / "protocol.json").read_text())
    truth_path = directory / "truth.npy"
    input_path = directory / "input.npz"
    if protocol["truth_sha256"] != _sha(truth_path):
        raise ValueError("reference predictions do not match the frozen protocol")
    if protocol["input_sha256"] != _sha(input_path):
        raise ValueError("stellar inputs do not match the frozen protocol")
    truth = np.load(truth_path, allow_pickle=False)
    t, e, fourth = _adaptive_shapes(galsim, truth)
    metrics = {}
    predictions = {}
    radius = np.hypot(*np.indices((SIZE, SIZE)) - SIZE // 2)

    def rms(values):
        return float(np.sqrt(np.mean(np.abs(values) ** 2)))

    methods = ["wavediff", "torchsky"]
    methods.extend(
        tool for tool in WAVEFRONT_ARMS if (directory / f"{tool}.json").exists()
    )
    for method in methods:
        result = directory / f"{method}.npy"
        meta = json.loads((directory / f"{method}.json").read_text())
        if meta["input_sha256"] != protocol["input_sha256"] or meta[
            "predictions_sha256"
        ] != _sha(result):
            raise ValueError(
                f"{method} products do not match the frozen input and record"
            )
        pred = np.load(result, allow_pickle=False)
        if pred.shape != truth.shape:
            raise ValueError(f"{method} predictions do not cover the same sources")
        predictions[method] = (pred, meta["version"], meta["source"])
        fit_t, fit_e, fit_fourth = _adaptive_shapes(galsim, pred)
        relative_pixel_error = np.linalg.norm(
            pred - truth, axis=(-2, -1)
        ) / np.linalg.norm(truth, axis=(-2, -1))
        metrics[method] = {
            "pixel_rms": rms(pred - truth),
            "mean_truth_pixel_rms": rms(truth),
            "per_star_relative_pixel_rms_quantiles": dict(
                zip(
                    ("median", "p90", "max"),
                    np.quantile(relative_pixel_error, (0.5, 0.9, 1)).tolist(),
                    strict=True,
                )
            ),
            "fractional_size_rms": rms(fit_t / t - 1),
            "ellipticity_error_rms": rms(fit_e - e),
            "fourth_moment_error_rms": rms(fit_fourth - fourth),
            "encircled_energy_rms": [
                rms(((pred - truth) * (radius <= r)).sum((-2, -1)))
                for r in (1, 2, 4, 8)
            ],
            "metadata": meta,
        }
    _write(
        directory / "score.json",
        {"protocol": protocol, "galsim": galsim.__version__, "metrics": metrics},
    )
    with np.load(input_path, allow_pickle=False) as data:
        export_campaign(directory, dict(data), truth, predictions, galsim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "wavediff", "torchsky", *WAVEFRONT_ARMS, "score")
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--throughput", type=Path, help="VIS throughput in SVO VOTable format"
    )
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument(
        "--fixture-seed",
        type=int,
        default=SEED,
        help="stellar catalogue and noise draw for prepare",
    )
    parser.add_argument(
        "--optics-seed",
        type=int,
        help="add an independently drawn OPD field with cubic spatial terms",
    )
    parser.add_argument(
        "--polish-steps",
        type=int,
        default=0,
        help="full-calibration L-BFGS steps for wavefront arms",
    )
    parser.add_argument(
        "--staged-wavefront",
        action="store_true",
        help="fit each focus start at successive spatial degrees before selecting with calibration stars",
    )
    parser.add_argument(
        "--wavediff-projection-cycles",
        type=int,
        default=0,
        help="fit nonparametric WaveDiff with upstream projection and reset between cycles",
    )
    args = parser.parse_args()
    if args.staged_wavefront and args.action not in WAVEFRONT_ARMS:
        parser.error("--staged-wavefront is only available for wavefront arms")
    if args.wavediff_projection_cycles < 0 or (
        args.wavediff_projection_cycles and args.action != "wavediff"
    ):
        parser.error(
            "--wavediff-projection-cycles must be nonnegative and is only available for wavediff"
        )
    if args.action == "prepare":
        if args.throughput is None:
            parser.error("prepare requires --throughput")
        prepare(
            args.work,
            args.throughput,
            seed=args.fixture_seed,
            optics_seed=args.optics_seed,
        )
    elif args.action == "score":
        score(args.work)
    else:
        if args.steps < 1:
            parser.error("--steps must be positive")
        if args.polish_steps < 0 or (
            args.polish_steps and args.action not in WAVEFRONT_ARMS
        ):
            parser.error(
                "--polish-steps must be nonnegative and is only available for wavefront arms"
            )
        fit(
            args.work,
            args.action,
            args.steps,
            polish_steps=args.polish_steps,
            staged_wavefront=args.staged_wavefront,
            projection_cycles=args.wavediff_projection_cycles,
        )


if __name__ == "__main__":
    main()
