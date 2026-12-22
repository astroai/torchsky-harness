import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from scripts.canfar.collect_psf_mccd import checkpoint_ablation, collect_ablation
from scripts.canfar.run_psf_megacam_ablation import (
    _gaia_query,
    _publish,
    _verify_exposure,
)
from scripts.canfar.submit_psf_mccd import (
    ABLATION_FILES,
    ABLATION_MANIFEST,
    launcher,
    payload,
)


def test_public_ablation_preserves_diagnostics_without_staging_inputs():
    destination = "/arc/projects/ots/torchsky-runs/psf-megacam-example"
    digest = "f" * 64
    boot = launcher(
        "public",
        cuda=True,
        mosaic_ablation=True,
        summary_directory=destination,
        digest=digest,
    )
    script = gzip.decompress(base64.urlsafe_b64decode(boot + "===")).decode()
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert f"results={destination}" in script
    assert 'tee "$results/session.log"' in script
    assert ' > "$results/exit-status"' in script
    assert "stage=/scratch/" in script and "--mosaic-ablation --cuda" in script
    assert f"'{digest}' payload.tar.gz | sha256sum -c -" in script
    with pytest.raises(ValueError, match="public"):
        launcher("local", mosaic_ablation=True, summary_directory=destination)


def test_cohort_bundle_carries_verified_images_and_common_gaia_cone(tmp_path):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / ABLATION_MANIFEST).read_text())
    rows = manifest["exposures"]
    assert len({row["exposure"] for row in rows}) == 6
    assert len({row["block"] for row in rows}) == 5
    assert "359.96000000,25.08000000,1.50000000" in _gaia_query(manifest["gaia"])
    subject = tmp_path / "src/torchsky/map/operators"
    subject.mkdir(parents=True)
    for name in ("empirical_psf.py", "epsf.py"):
        (subject / name).write_text("# Frozen subject fixture\n")
    encoded = payload(root, tmp_path, True, mosaic_ablation=True)
    raw = base64.urlsafe_b64decode(encoded + "===")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        assert set(ABLATION_FILES) <= set(archive.getnames())
        assert (
            archive.extractfile(ABLATION_MANIFEST).read()
            == (root / ABLATION_MANIFEST).read_bytes()
        )


def test_archive_and_partial_batch_recovery(tmp_path, capsys):
    image = tmp_path / "fits"
    image.write_bytes(b"science pixels")
    archive = {
        "size_bytes": image.stat().st_size,
        "md5": hashlib.md5(image.read_bytes(), usedforsecurity=False).hexdigest(),
    }
    _verify_exposure(archive, image)
    image.write_bytes(b"damaged pixels")
    with pytest.raises(ValueError, match="archive md5"):
        _verify_exposure(archive, image)

    report = tmp_path / "report.json"
    report.write_text(
        '{"exposures":{"2784453":{"status":"scored"},"2784455":{"status":"failed"}}}'
    )
    _publish(report, "MEGACAM_BATCH")
    output = tmp_path / "receipt"
    collect_ablation(capsys.readouterr().out, "test", output)
    recovered = json.loads((output / "summary.json").read_text())
    assert recovered["available_exposure_reports"] == {
        "2784453": {"status": "missing_log_output"}
    }


def test_exposure_checkpoints_survive_log_truncation(tmp_path, capsys):
    report = tmp_path / "report.json"
    report.write_text('{"measured_ccds":40}')
    checkpoint = tmp_path / "partial"
    _publish(report, "MEGACAM_2784453")
    first = capsys.readouterr().out
    assert checkpoint_ablation(first, "first-job", checkpoint) == ["2784453"]
    assert checkpoint_ablation(first, "first-job", checkpoint) == ["2784453"]
    _publish(report, "MEGACAM_2784455")
    second = capsys.readouterr().out
    assert checkpoint_ablation(second, "first-job", checkpoint) == [
        "2784453",
        "2784455",
    ]
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    report.write_text(
        json.dumps(
            {
                "exposures": {"2784453": {"status": "scored"}},
                "paired_results": {"exposures": {"2784453": {"report_sha256": digest}}},
            }
        )
    )
    _publish(report, "MEGACAM_BATCH")
    dest = tmp_path / "final"
    collect_ablation(capsys.readouterr().out, "first-job", dest, checkpoints=checkpoint)
    result = json.loads((dest / "summary.json").read_text())
    assert result["available_exposure_reports"]["2784453"]["score_sha256"] == digest
    with pytest.raises(ValueError, match="another CANFAR session"):
        checkpoint_ablation(second, "another-job", checkpoint)
    report.write_text('{"measured_ccds":39}')
    _publish(report, "MEGACAM_2784453")
    with pytest.raises(ValueError, match="conflicting CANFAR checkpoint"):
        checkpoint_ablation(capsys.readouterr().out, "first-job", checkpoint)
