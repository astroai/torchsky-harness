"""Send the campaign to CANFAR: its files to /arc, or a session to the queue.

The account comes from ``CADC_USERNAME`` and ``CADC_PASSWORD``; nothing of it is printed or stored.

usage: submit.py files [--fields SET.json] [--torchsky CHECKOUT]
       submit.py prepare SET [--sessions 3]
       submit.py train SET [--name torchsky-many-fields-32] -- ARGS OF train.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlencode

HERE = Path(__file__).resolve().parent
PATH = "/projects/astroai/torchsky/onesky/many_fields"
ROOT = f"/arc{PATH}"
IMAGE = "images.canfar.net/astroai/base:latest"
LOGIN = "https://cadc-west-01.canfar.net/ac/login"
ARC = "https://ws-uv.canfar.net/arc"
SESSIONS = "https://ws-uv.canfar.net/skaha/v1/session"
FOLDER = """<?xml version="1.0" encoding="UTF-8"?>
<vos:node xmlns:vos="http://www.ivoa.net/xml/VOSpace/v2.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
 uri="vos://cadc.nrc.ca~arc{path}" xsi:type="vos:ContainerNode"><vos:properties/><vos:nodes/></vos:node>"""
CODE = (
    "batches.py",
    "canfar.sh",
    "filters.py",
    "nircam.py",
    "one_rule.py",
    "prepare.py",
    "train.py",
)


class Canfar:
    def __init__(self) -> None:
        account = {
            "username": os.environ["CADC_USERNAME"],
            "password": os.environ["CADC_PASSWORD"],
        }
        self._token = (
            urllib.request.urlopen(LOGIN, urlencode(account).encode(), timeout=60)
            .read()
            .decode()
            .strip()
        )

    def ask(
        self,
        url: str,
        method: str = "GET",
        data: bytes | None = None,
        kind: str | None = None,
    ) -> bytes:
        request = urllib.request.Request(
            url, data, {"Authorization": f"Bearer {self._token}"}, method=method
        )
        if kind:
            request.add_header("Content-Type", kind)
        with urllib.request.urlopen(request, timeout=300) as answer:
            return answer.read()

    def folder(self) -> None:
        """Make the campaign's folder, unless it is there."""
        node = f"{ARC}/nodes{quote(PATH)}"
        try:
            self.ask(f"{node}?limit=0")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            self.ask(node, "PUT", FOLDER.format(path=PATH).encode(), "text/xml")

    def put(self, name: str, data: bytes) -> None:
        self.ask(
            f"{ARC}/files{quote(PATH)}/{quote(name)}",
            "PUT",
            data,
            "application/octet-stream",
        )
        print(f"{ROOT}/{name}: {len(data)} bytes")

    def start(self, name: str, arguments: str, cores: int, ram: int, gpus: int) -> str:
        params = [
            ("name", name),
            ("image", IMAGE),
            ("cores", cores),
            ("ram", ram),
            ("type", "headless"),
        ]
        params += [
            ("cmd", "bash"),
            ("args", f"{ROOT}/canfar.sh {arguments}"),
            ("env", f"MANY_FIELDS={ROOT}"),
        ]
        params += [("gpus", gpus)] if gpus else []
        return (
            self.ask(
                SESSIONS,
                "POST",
                urlencode(params).encode(),
                "application/x-www-form-urlencoded",
            )
            .decode()
            .strip()
        )


def packed(names: tuple[str, ...]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as bundle:
        for name in names:
            bundle.add(HERE / name, name)
    return out.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("files", "prepare", "train"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--fields", type=Path)
    p.add_argument("--torchsky", type=Path)
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--cores", type=int, default=16)
    p.add_argument("--ram", type=int, default=48)
    p.add_argument("--name", default="torchsky-many-fields")
    a = p.parse_args()
    canfar = Canfar()
    if a.what == "files":
        canfar.folder()
        canfar.put("code.tar.gz", packed(CODE))
        canfar.put("canfar.sh", (HERE / "canfar.sh").read_bytes())
        if a.fields:
            canfar.put(
                a.fields.name, json.dumps(json.loads(a.fields.read_text())).encode()
            )
        if a.torchsky:
            canfar.put(
                "torchsky.tar.gz",
                subprocess.check_output(
                    ["git", "-C", str(a.torchsky), "archive", "--format=tar.gz", "HEAD"]
                ),
            )
    elif a.what == "prepare":
        for k in range(a.sessions):
            print(
                canfar.start(
                    f"{a.name}-{k + 1}", f"prepare {a.rest[0]}", a.cores, a.ram, 0
                )
            )
    else:
        print(canfar.start(a.name, " ".join(["train", *a.rest]), a.cores, a.ram, 1))


if __name__ == "__main__":
    main()
