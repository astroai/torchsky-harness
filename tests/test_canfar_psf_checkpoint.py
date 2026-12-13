"""Check the independent score transport without calling CANFAR."""

import base64
import gzip
import os
import subprocess

import pytest

from scripts.canfar import _psf_checkpoint as checkpoint
from scripts.canfar import submit_psf_decam, submit_psf_mccd


def test_only_named_vault_outputs():
    for prefix in ("vault:/", "vault:test/..", "vos:test", "vault:a;id"):
        with pytest.raises(ValueError):
            checkpoint.destination(prefix, "psf-test")


def test_backup_launchers_parse():
    vault = checkpoint.destination("vault:test/psf", "psf-trial")
    scripts = (
        submit_psf_decam.launcher(False, "a" * 64, "psf-trial", vault=vault),
        submit_psf_mccd.launcher(
            "public",
            mosaic_ablation=True,
            summary_directory="/arc/projects/ots/test",
            digest="b" * 64,
            vault=vault,
        ),
    )
    for encoded in scripts:
        script = gzip.decompress(base64.urlsafe_b64decode(encoded + "===")).decode()
        assert f"target={vault}" in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


@pytest.mark.parametrize("rc,offline", [(0, False), (11, False), (13, True), (0, True)])
def test_vault_result_keeps_exit_and_only_score_lines(tmp_path, rc, offline):
    def executable(name, body):
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    executable("timeout", 'shift\nexec "$@"')
    executable("vcp", "exit 1" if offline else 'cp "$1" "$2"')
    body = f"""set -eu
echo installer-message
echo DECAM_PAYLOAD_SHA256 example
echo MEGACAM_1234567_SCORE_BASE64 YQ==
echo MEGACAM_BATCH_EXIT 0
echo MOSAIC_ABLATION_EXIT {rc}
exit {rc}"""
    script = checkpoint.wrap(body, "backup").replace("/scratch/", f"{tmp_path}/")
    result = subprocess.run(
        ["bash"],
        input=script,
        text=True,
        capture_output=True,
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    assert result.returncode == rc
    if offline:
        assert "PSF_VAULT_UNAVAILABLE" in result.stderr
    else:
        assert (tmp_path / "backup.started").exists()
        scores = (tmp_path / "backup.scores.log").read_text().splitlines()
        assert scores == [
            line.removeprefix("echo ") for line in body.splitlines()[2:-1]
        ] + [f"PSF_WORKER_EXIT {rc}"]
