"""Retain machine-readable public PSF scores independently of the ARC mount."""

from __future__ import annotations

import re
import shlex


def destination(prefix: str, run_id: str) -> str:
    if not re.fullmatch(r"vault:[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", prefix):
        raise ValueError("expected vault:account or a directory below it")
    if not re.fullmatch(r"psf-[a-z0-9-]+", run_id):
        raise ValueError("invalid PSF run ID")
    return f"{prefix}/{run_id}"


def wrap(body: str, output: str) -> str:
    # A foreground pipeline waits for the last score line even when the worker
    # uses process substitution to mirror diagnostics to ARC. Never send raw
    # installer logs, shell environments, or images to Vault.
    return f"""set -eu
export PYTHONNOUSERSITE=1
unset PYTHONPATH
backup=$(mktemp -d /scratch/psf-checkpoint.XXXXXXXX)
target={shlex.quote(output)}
upload() {{
  if ! timeout 120 vcp "$backup/$1" "$target.$1"; then
    printf 'PSF_VAULT_UNAVAILABLE %s\\n' "$1" >&2
  fi
}}
printf 'PSF_STARTED %s\\n' "$target" > "$backup/started"
upload started
set +e
bash <<'PSF_WORKER_END' 2>&1 | tee "$backup/worker.log"
{body}
PSF_WORKER_END
rc=${{PIPESTATUS[0]}}
grep -E '^(DECAM|MEGACAM_([0-9]+|BATCH)|MOSAIC_ABLATION)_(PAYLOAD_SHA256|SCORE_SHA256|SCORE_BASE64|EXIT) ' "$backup/worker.log" > "$backup/scores.log"
printf 'PSF_WORKER_EXIT %d\\n' "$rc" >> "$backup/scores.log"
upload scores.log
exit "$rc"
"""
