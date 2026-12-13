"""Inventory the NOIRLab archive metadata for repeated DECam bulge pointings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

BASE_URL = "https://astroarchive.noirlab.edu"
FIND_URL = f"{BASE_URL}/api/adv_search/find/"
FILE_FIELDS = (
    "archive_filename", "md5sum", "proposal", "caldat", "dateobs_center", "ra_center",
    "dec_center", "proc_type", "prod_type", "ifilter", "exposure", "OBJECT", "EXPNUM",
    "NEXTEND", "url", "filesize", "original_filename", "release_date",
)
HDU_FIELDS = (
    "file:archive_filename", "file:md5sum", "hdu:hdu_idx", "hdu:CCDNUM", "hdu:DETPOS",
    "hdu:EXTNAME",
)
COHORTS = {
    "2021": ("2021A-0113", (270.75, 271.03), (-29.67, -29.39), {"DECaPS-East"}),
    "2023": ("2023A-716082", (270.75, 271.03), (-29.67, -29.39), {"DECaPS-East"}),
    "2013": ("2013A-0719", (270.75, 271.03), (-30.17, -29.89), {"B1"}),
    "bdbs0529": ("2013A-0529", (270.37, 271.41), (-30.55, -29.01), {"B1", "lp1.4m3.8"}),
    "bdbs0480": ("2014A-0480", (270.37, 271.41), (-30.55, -29.01), {"1396_lb_+01.4-03.8_short.json"}),
}
SAMPLE_EXPOSURES = {
    "2021": (975918, 975920, 975921, 975922, 975928),
    "2023": (1179800, 1179801, 1179802, 1179803),
    "2013": (209782,),
    "bdbs0529": (207866,),
    "bdbs0480": (325136,),
}
PRODUCT_CODES = {"i": "image", "d": "dqmask", "w": "wtmap"}
NATIVE_NAME = re.compile(r"(c4d_\d{6}_\d{6})_oo([idw])_([A-Za-z0-9]+_v\d+\.fits\.fz)")


def archive_query(cache, name, outfields, search, *, hdu=False, replay=False):
    rectype, limit = ("hdu", 100) if hdu else ("file", 10_000)
    endpoint = f"{FIND_URL}?rectype={rectype}&limit={limit}"
    query = {"outfields": list(outfields), "search": search}
    cache_file = cache / f"torchsky-neon-{name}.json"
    if replay:
        body = cache_file.read_bytes()
    else:
        request = Request(
            endpoint,
            data=json.dumps(query).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=40) as response:
            body = response.read()
    payload = json.loads(body)
    if not isinstance(payload, list) or not payload or "HEADER" not in payload[0]:
        raise ValueError(f"{name}: invalid archive response {str(payload)[:250]}")
    if payload[0].get("PARAMETERS", {}).get("json_payload") != query:
        raise ValueError(f"{name}: archive response does not match the query")
    rows = payload[1:]
    if len(rows) >= limit:
        raise ValueError(f"{name}: result reached the row cap of {limit}")
    if not replay:
        cache.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(body)
    return rows, {
        "endpoint": endpoint, "request": query, "rows": len(rows),
        "response_sha256": hashlib.sha256(body).hexdigest(),
    }


def match_products(rows, objects, today):
    variants = defaultdict(lambda: defaultdict(list))
    files = []
    for row in rows:
        if row["OBJECT"] not in objects or not row["release_date"] or row["release_date"] > today:
            continue
        file = {key: row[key] for key in FILE_FIELDS}
        file["archive_filename"] = Path(file["archive_filename"]).name
        md5 = file["md5sum"]
        if not re.fullmatch(r"[a-f0-9]{32}", md5) or file["url"] != f"{BASE_URL}/api/retrieve/{md5}/":
            raise ValueError(f"invalid file identity {md5}")
        files.append(file)
        match = NATIVE_NAME.fullmatch(file["archive_filename"])
        if match and file["EXPNUM"] is not None:
            stamp, code, suffix = match.groups()
            product = file["prod_type"]
            if PRODUCT_CODES[code] != product:
                raise ValueError(f"filename and archive disagree on product for {md5}")
            variants[file["EXPNUM"], stamp, suffix][product].append(file)

    triples = []
    for products in variants.values():
        if products.keys() != PRODUCT_CODES.values() and set(products) != set(PRODUCT_CODES.values()):
            continue
        if any(len(files) != 1 for files in products.values()):
            continue
        triple = {kind: values[0] for kind, values in products.items()}
        for field in ("EXPNUM", "ifilter", "caldat", "proposal", "original_filename"):
            if len({file[field] for file in triple.values()}) != 1:
                raise ValueError(f"product lineage differs in {field}: {triple['image']['md5sum']}")
        triples.append(triple)
    return files, triples


def detector_sample(cache, triple, replay):
    products = {}
    rosters = []
    for kind, file in triple.items():
        md5 = file["md5sum"]
        rows, query = archive_query(
            cache, f"hdu-{md5}", HDU_FIELDS,
            [["file:instrument", "decam"], ["file:proc_type", "instcal"], ["file:md5sum", md5]],
            hdu=True, replay=replay,
        )
        if not all(row["file:md5sum"] == md5 for row in rows):
            raise ValueError(f"HDU rows do not belong to {md5}")
        roster = sorted(
            (row["hdu:hdu_idx"], row["hdu:CCDNUM"], row["hdu:DETPOS"], row["hdu:EXTNAME"])
            for row in rows if row["hdu:hdu_idx"] > 0
        )
        indices, ccdnums, positions, names = zip(*roster, strict=True)
        duplicates = sorted(ccd for ccd, count in Counter(ccdnums).items() if count > 1)
        products[kind] = {
            "query": query, "file": file, "science_extensions": len(roster),
            "missing_ccdnums": sorted(set(range(1, 63)) - set(ccdnums)),
            "duplicate_ccdnums": duplicates,
            "consistent_names_and_unique_indices": positions == names and len(set(indices)) == len(roster),
        }
        rosters.append(roster)
    valid_identity = all(
        product["consistent_names_and_unique_indices"] and not product["duplicate_ccdnums"]
        for product in products.values()
    )
    return {
        "matching_roster": valid_identity and all(roster == rosters[0] for roster in rosters),
        "products": products,
    }


def summarize(files, triples):
    by_exposure = defaultdict(list)
    for triple in triples:
        by_exposure[triple["image"]["EXPNUM"]].append(triple)
    by_band = defaultdict(list)
    for variants in by_exposure.values():
        image = variants[0]["image"]
        by_band[image["ifilter"].split()[0]].append(image)
    nights = {image["caldat"] for images in by_band.values() for image in images}
    return {
        "public_rows_by_product": dict(Counter(row["prod_type"] for row in files)),
        "distinct_science_exposures": len({row["EXPNUM"] for row in files if row["prod_type"] == "image"}),
        "native_product_triplets": len(triples),
        "exposures_with_named_native_triplet": len(by_exposure),
        "exposures_with_multiple_named_native_triplets": sum(len(versions) > 1 for versions in by_exposure.values()),
        "observing_nights": sorted(nights),
        "exposures_by_band": {band: len(rows) for band, rows in sorted(by_band.items())},
        "bytes_all_triplets": sum(file["filesize"] for triple in triples for file in triple.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--include-triplets", action="store_true")
    args = parser.parse_args()
    started = datetime.now(UTC)
    inventory = {"generated_utc": started.isoformat(), "replayed": args.replay, "cohorts": {}}
    for key, (proposal, ra, dec, objects) in COHORTS.items():
        rows, query = archive_query(
            args.responses_dir, key, FILE_FIELDS,
            [["instrument", "decam"], ["proc_type", "instcal"], ["ra_center", *ra],
             ["dec_center", *dec], ["proposal", proposal]],
            replay=args.replay,
        )
        files, triples = match_products(rows, objects, started.date().isoformat())
        samples = {}
        for expnum in SAMPLE_EXPOSURES[key]:
            variants = [triple for triple in triples if triple["image"]["EXPNUM"] == expnum]
            if len(variants) != 1:
                raise ValueError(f"expected one named sample triplet for exposure {expnum}")
            samples[expnum] = detector_sample(args.responses_dir, variants[0], args.replay)
        cohort = {
            "proposal": proposal, "objects": sorted(objects), "file_query": query,
            "summary": summarize(files, triples), "hdu_samples": samples,
        }
        if args.include_triplets:
            cohort["triplets"] = sorted(triples, key=lambda p: (p["image"]["EXPNUM"], p["image"]["archive_filename"]))
        inventory["cohorts"][key] = cohort
    args.output.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
