from __future__ import annotations

from contextlib import nullcontext
from hashlib import md5, sha256
from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from benchmarks import stage_psf_wircam_bulge as wircam


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Exercise real roster and byte verification with small local stand-ins."""
    manifest = json.loads(wircam.MANIFEST.read_bytes())
    contents = {}
    root = tmp_path / "images"
    root.mkdir()
    for pair in manifest["pairs"]:
        for metadata in pair["products"].values():
            name = metadata["uri"].split("/")[-1]
            contents[name] = data = name.encode()
            (root / name).write_bytes(data)
            metadata.update(
                bytes=len(data),
                md5=md5(data, usedforsecurity=False).hexdigest(),
                sha256=sha256(data).hexdigest(),
            )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(wircam, "MANIFEST", manifest_path)
    inspected = []
    monkeypatch.setattr(
        wircam, "_inspect_product", lambda *args: inspected.append(args)
    )
    return root, contents, manifest, inspected


def test_verified_pairs_preserves_the_complete_chronological_roster(archive):
    root, _, manifest, inspected = archive
    pairs = wircam.verified_pairs(root)
    assert [odometer for odometer, _, _ in pairs] == list(wircam.IDS)
    assert inspected == [
        (path, odometer, pair["mjd_utc_start"], role)
        for (odometer, s_path, p_path), pair in zip(
            pairs, manifest["pairs"], strict=True
        )
        for role, path in (("s", s_path), ("p", p_path))
    ]
    assert all(
        s_path == root / f"{odometer}s.fits.fz"
        and p_path == root / f"{odometer}p.fits.fz"
        for odometer, s_path, p_path in pairs
    )


@pytest.mark.parametrize("damage", ["missing", "size", "digest"])
def test_verification_stops_before_opening_any_fits(archive, damage):
    root, contents, _, inspected = archive
    name = f"{wircam.IDS[-1]}p.fits.fz"
    path = root / name
    if damage == "missing":
        path.unlink()
        message = "missing regular"
    elif damage == "size":
        path.write_bytes(b"")
        message = "wrong size"
    else:
        path.write_bytes(b"x" * len(contents[name]))
        message = "checksum mismatch"
    with pytest.raises(ValueError, match=message):
        wircam.verified_pairs(root)
    assert inspected == []


@pytest.mark.parametrize(
    ("damage", "message"),
    [("roster", "frozen exposure roster"), ("url", "invalid CADC location")],
)
def test_download_rejects_manifest_changes_before_network(
    archive, monkeypatch, damage, message
):
    root, _, manifest, _ = archive
    if damage == "roster":
        manifest["pairs"] = manifest["pairs"][:-1]
    else:
        manifest["pairs"][-1]["products"]["p"]["url"] = "https://example.invalid/file"
    wircam.MANIFEST.write_text(json.dumps(manifest))

    def unexpected_download(*args):
        pytest.fail("network opened before the manifest was verified")

    monkeypatch.setattr(wircam, "build_opener", unexpected_download)
    with pytest.raises(ValueError, match=message):
        wircam._stage_pairs(root, download=True)


@pytest.mark.parametrize("broken_download", [False, True])
def test_download_only_replaces_with_verified_bytes(
    archive, monkeypatch, broken_download
):
    root, contents, _, _ = archive
    good = root / f"{wircam.IDS[0]}s.fits.fz"
    original_stat = good.stat()
    corrupt = root / f"{wircam.IDS[0]}p.fits.fz"
    corrupt.write_bytes(b"corrupt")
    requests = []

    def open_response(url, *, timeout):
        requests.append(url)
        data = b"truncated" if broken_download else contents[corrupt.name]
        return BytesIO(data)

    monkeypatch.setattr(
        wircam, "build_opener", lambda *_: SimpleNamespace(open=open_response)
    )
    if broken_download:
        with pytest.raises(ValueError, match="wrong size"):
            wircam._stage_pairs(root, download=True)
        assert corrupt.read_bytes() == b"corrupt"
    else:
        assert len(wircam._stage_pairs(root, download=True)) == len(wircam.IDS)
        assert corrupt.read_bytes() == contents[corrupt.name]

    assert requests == [wircam.ARCHIVE + corrupt.name]
    assert (good.stat().st_ino, good.stat().st_mtime_ns) == (
        original_stat.st_ino,
        original_stat.st_mtime_ns,
    )
    assert not list(root.glob(".*"))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("primary", "EXPNUM"),
        ("detector", "detector roster"),
        ("shape", "unexpected dimensions"),
        ("sky", "sky-subtraction state"),
    ],
)
def test_fits_metadata_rejects_misidentified_products(
    tmp_path, monkeypatch, damage, message
):
    odometer, mjd = wircam.IDS[0], 57147.6110385
    primary = {
        "EXPNUM": odometer,
        "MJD-OBS": mjd,
        "DATE-OBS": "2015-05-05",
        "EXPTIME": 15.0,
        "INSTRUME": "WIRCam",
        "TELESCOP": "CFHT 3.6m",
        "OBJECT": "OGLE-2008-BLG-270",
        "FILTER": "H",
    }
    hdus = [SimpleNamespace(header=primary)]
    hdus.extend(
        SimpleNamespace(
            header={
                "EXTNAME": name,
                "ZNAXIS": 2,
                "ZNAXIS1": 2048,
                "ZNAXIS2": 2048,
                "SKYSUBTR": "yes",
            }
        )
        for name in wircam.DETECTORS
    )
    if damage == "primary":
        hdus[0].header["EXPNUM"] = -1
    else:
        key, value = {
            "detector": ("EXTNAME", "unmatched"),
            "shape": ("ZNAXIS1", 1024),
            "sky": ("SKYSUBTR", "no"),
        }[damage]
        hdus[1].header[key] = value

    monkeypatch.setattr(wircam.torchfits, "open", lambda _: nullcontext(hdus))
    with pytest.raises(ValueError, match=message):
        wircam._inspect_product(tmp_path / f"{odometer}p.fits.fz", odometer, mjd, "p")


def test_archive_get_redirect_only_to_https_storage():
    from urllib.request import Request

    redirect = wircam._ArchiveRedirects()
    req = Request(wircam.ARCHIVE + "1801977p.fits.fz")

    def follow(destination):
        return redirect.redirect_request(req, None, 303, "See Other", {}, destination)

    mirror = "https://ws-uv.canfar.net/minoc/files/test"
    assert follow(mirror).full_url == mirror
    for other in (
        "http://ws-uv.canfar.net/minoc/files/test",
        "https://ws-uv.canfar.net.example.com/a",
        "https://example.com/a",
    ):
        assert follow(other) is None
