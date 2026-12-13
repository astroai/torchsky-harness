"""Bounded tests for the scratch-only DECam CANFAR launcher."""

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest

from scripts.canfar import submit_psf_decam as launch


@pytest.fixture
def sources(tmp_path, monkeypatch):
    root = tmp_path / "harness"
    subject = tmp_path / "torchsky"
    monkeypatch.setattr(launch, "ROOT", root)
    for filename in launch.HARNESS_FILES:
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(filename)
    operators = subject / "src/torchsky/map/operators"
    operators.mkdir(parents=True)
    for filename in launch.OVERLAY:
        (operators / filename).write_text(filename)
    return root, subject


def test_archive_freezes_only_the_required_files(sources):
    root, subject = sources
    (root / "unrelated.txt").write_text("ignored")
    data = launch.payload(root, subject)
    assert data == launch.payload(root, subject)
    names = {*launch.HARNESS_FILES, *(f"subject-overlay/{x}" for x in launch.OVERLAY)}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        assert set(archive.getnames()) == names
        for item in archive.getmembers():
            expected = item.name.removeprefix("subject-overlay/")
            assert item.isfile()
            assert archive.extractfile(item).read() == expected.encode()


@pytest.mark.parametrize("cpu", [False, True])
def test_submission_posts_frozen_bytes_and_records_receipt(
    sources, tmp_path, monkeypatch, capsys, cpu
):
    root, subject = sources
    receipt = tmp_path / "receipt.json"
    requests = []

    class Session:
        def __enter__(self):
            return SimpleNamespace(client=SimpleNamespace(post=self.post))

        def __exit__(self, *exc):
            pass

        def post(self, path, *, content, headers):
            assert path == "session"
            assert headers == {"Content-Type": "application/x-www-form-urlencoded"}
            requests.append(parse_qs(content.decode()))
            return SimpleNamespace(status_code=200, text="abcd1234\n")

    monkeypatch.setitem(
        sys.modules, "canfar.sessions", SimpleNamespace(Session=Session)
    )
    args = ["--subject", str(subject), "--receipt", str(receipt)]
    launch.main([*args, "--cpu"] if cpu else args)
    assert capsys.readouterr().out == "abcd1234\n"
    (request,) = requests
    assert request.get("gpus", []) == ([] if cpu else ["1"])
    assert request["cores"] == ["4"] and request["ram"] == ["12"]
    assert request["type"] == ["headless"]
    assert request["image"] == ["images.canfar.net/astroai/improc:latest"]
    assert request["args"][0].split() == ["-c", launch.BOOTSTRAP]
    variables = dict(item.split("=", 1) for item in request["env"])
    assert all("=" not in value for value in variables.values())
    archive = base64.urlsafe_b64decode(variables["DECAM_PAYLOAD"] + "===")
    assert archive == launch.payload(root, subject)
    bootstrap = gzip.decompress(
        base64.urlsafe_b64decode(variables["DECAM_BOOT"] + "===")
    ).decode()
    device = "cpu" if cpu else "cuda"
    expected_digest = hashlib.sha256(archive).hexdigest()
    assert f"work={launch.WORK}" in bootstrap
    assert f"'{expected_digest}' payload.tar.gz | sha256sum -c -" in bootstrap
    assert f'"$work/bundle/{launch.RUNNER}" "$work" {device}' in bootstrap
    subprocess.run(["bash", "-n"], input=bootstrap, text=True, check=True)
    record = json.loads(receipt.read_text())
    assert record["session"] == "abcd1234"
    assert record["payload_sha256"] == expected_digest
    assert record["payload_bytes"] == len(archive)
    assert f"results={record['summary_directory']}" in bootstrap
    assert record["summary_directory"].endswith(expected_digest[:10])
    assert record["requested_gpus"] == int(not cpu)

    with pytest.raises(SystemExit, match="2"):
        launch.main(args)
    assert len(requests) == 1


def test_worker_rejects_paths_outside_scratch(tmp_path):
    runner = Path(__file__).resolve().parents[1] / launch.RUNNER
    subprocess.run(["bash", "-n", runner], check=True)
    # The worker uses GNU realpath; BSD realpath on macOS lacks -e.
    realpath = tmp_path / "realpath"
    realpath.write_text('#!/bin/sh\nprintf "%s\\n" "$3"\n')
    realpath.chmod(0o755)
    result = subprocess.run(
        ["bash", runner, tmp_path, "cpu"],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert result.stderr == "work must be under /scratch\n"


def test_collector_rechecks_every_chip_and_held_photometry(tmp_path):
    from benchmarks.bench_psf_decam_multiband import ARMS, CHIPS, VISITS, _aggregate
    from scripts.canfar.collect_psf_decam import collect, verify

    scores = dict(
        aperture_fractional_rms=0.2,
        aperture_median_fractional_bias=-0.01,
        free_sky_aperture_fractional_rms=0.3,
        relative_pixel_rms=0.2,
        median_absolute_aperture_error=0.05,
    )
    rows = {
        (v, c): dict(
            training=10, held=3, failures={}, metrics={a: scores for a in ARMS}
        )
        for v in VISITS
        for c in CHIPS
    }
    manifest = hashlib.sha256((launch.ROOT / launch.MANIFEST).read_bytes()).hexdigest()
    result = dict(
        manifest_sha256=manifest,
        device="cuda",
        complete=True,
        failed_visits={},
        visits=VISITS,
        expected_chips=CHIPS,
        coverage=_aggregate(rows),
        ccd={f"{v}/{c}": r for (v, c), r in rows.items()},
        joint={
            a: dict(training=3050, held=915) for a in ARMS if a.startswith("torchsky_")
        },
        minimum_split_distance_arcsec=3.0,
        r_repeat=dict(
            pairs=103,
            methods={
                a: dict(median_offset_mag=1.0, rms_mag=0.02, median_abs_mag=0.01)
                for a in ARMS
            },
        ),
    )
    raw = json.dumps(result).encode()
    packed = base64.b64encode(gzip.compress(raw)).decode()
    digest = hashlib.sha256(raw).hexdigest()
    payload = "a" * 64
    path = tmp_path / "test.log"
    path.write_text(
        f"DECAM_PAYLOAD_SHA256 {payload}\nDECAM_SCORE_SHA256 {digest} score.json\n"
        f"DECAM_SCORE_BASE64 {packed}\nDECAM_EXIT 0\n"
    )
    receipt = dict(session="fixture", payload_sha256=payload, requested_gpus=1)
    dest = tmp_path / "out"
    collect(path, receipt, dest)
    assert gzip.decompress((dest / "score.json.gz").read_bytes()) == raw
    assert (
        json.loads((dest / "summary.json").read_text())["coverage"]["overall"]["paired"]
        == 305
    )
    with pytest.raises(ValueError, match="payload mismatch"):
        collect(path, {**receipt, "payload_sha256": "e" * 64}, tmp_path / "changed")
    decoded = json.loads(raw)
    decoded["coverage"]["overall"]["paired"] = 304
    with pytest.raises(ValueError, match="coverage"):
        verify(decoded, manifest, "cuda")
    decoded = json.loads(raw)
    del decoded["ccd"]["975918/62"]
    with pytest.raises(ValueError, match="detector-visit"):
        verify(decoded, manifest, "cuda")
    decoded = json.loads(raw)
    del decoded["r_repeat"]["methods"]["psfex"]
    with pytest.raises(ValueError, match="repeated-star"):
        verify(decoded, manifest, "cuda")
