"""Send the comparison of ``measure_psf`` with Piff and PSFEx to one CANFAR session with a GPU.

The code of ``benchmarks``, the last commit of a torchsky checkout and the exposure go to /arc in one archive named
after its content. The account comes from ``CADC_USERNAME`` and ``CADC_PASSWORD``; nothing of it is printed or stored.

usage: submit.py --torchsky CHECKOUT EXPOSURE.fits NAME [--cores 8] [--ram 24] [--cpu] [-- ARGS of the benchmark]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.parse import quote, urlencode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_record/many_fields"))
from submit import ARC, SESSIONS, Canfar  # noqa: E402

PATH = "/projects/astroai/torchsky/measured_psf"
IMAGE = "images.canfar.net/astroai/improc:latest"
FILES = "__init__.py", "_psfex.py", "bench_measured_psf.py"


def bundle(torchsky: Path, exposure: Path) -> bytes:
    git = ["git", "-C", str(torchsky), "archive", "--format=tar", "--prefix=torchsky/"]
    out = io.BytesIO(subprocess.check_output([*git, "HEAD"]))
    benchmarks = HERE.parents[1] / "benchmarks"
    files = {f"benchmarks/{name}": benchmarks / name for name in FILES}
    with tarfile.open(fileobj=out, mode="a") as tar:
        for name, path in {**files, "exposure.fits": exposure}.items():
            entry = tarfile.TarInfo(name)  # without dates and owners
            entry.size = path.stat().st_size
            with path.open("rb") as file:
                tar.addfile(entry, file)
    return out.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("exposure", type=Path)
    p.add_argument("name", help="of the session and of its result")
    p.add_argument("rest", nargs="*", help="arguments of the benchmark")
    p.add_argument("--torchsky", type=Path, required=True)
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--ram", type=int, default=24)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    canfar = Canfar()
    code, script = bundle(a.torchsky, a.exposure), (HERE / "canfar.sh").read_bytes()
    name = hashlib.sha256(code + script).hexdigest()[:12]
    canfar.folder(PATH)
    for suffix, data in ((".tar", code), (".sh", script)):
        if not canfar.exists(f"{PATH}/{name}{suffix}"):
            url = f"{ARC}/files{quote(PATH)}/{name}{suffix}"
            canfar.ask(url, "PUT", data, "application/octet-stream")
    params = {
        "name": a.name,
        "image": IMAGE,
        "cores": a.cores,
        "ram": a.ram,
        "type": "headless",
        "cmd": "bash",
        "args": " ".join([f"/arc{PATH}/{name}.sh", a.name, *a.rest]),
    }
    if not a.cpu:
        params["gpus"] = 1
    form, kind = urlencode(params).encode(), "application/x-www-form-urlencoded"
    print(a.name, canfar.ask(SESSIONS, "POST", form, kind).decode().strip())


if __name__ == "__main__":
    main()
