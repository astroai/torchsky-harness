"""Freeze the public DECaPS-East native multiband mosaic cohort and night splits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

SEARCH = (
    "https://astroarchive.noirlab.edu/api/adv_search/find/?rectype=file&limit=10000"
)
PROPOSALS = {2021: "2021A-0113", 2023: "2023A-716082"}
FIELDS = [
    "archive_filename",
    "md5sum",
    "proposal",
    "caldat",
    "dateobs_center",
    "ra_center",
    "dec_center",
    "proc_type",
    "prod_type",
    "ifilter",
    "exposure",
    "OBJECT",
    "EXPNUM",
    "filesize",
    "release_date",
]
PRODUCT_CODE = {"image": "ooi", "dqmask": "ood", "wtmap": "oow"}
BANDS = set("griz")


def search_payload(proposal):
    return {
        "outfields": FIELDS,
        "search": [
            ["instrument", "decam"],
            ["proc_type", "instcal"],
            ["ra_center", 270.75, 271.03],
            ["dec_center", -29.67, -29.39],
            ["proposal", proposal],
        ],
    }


def query(proposal):
    request = Request(
        SEARCH,
        data=json.dumps(search_payload(proposal)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def inventory(rows, as_of):
    groups = defaultdict(dict)
    for row in rows:
        if (
            row.get("OBJECT") != "DECaPS-East"
            or row.get("prod_type") not in PRODUCT_CODE
        ):
            continue
        if row["proc_type"].lower() != "instcal" or row["release_date"][:10] > as_of:
            continue
        filename = Path(row["archive_filename"]).name
        product = row["prod_type"]
        band = row["ifilter"].split()[0]
        if band not in BANDS:
            continue
        code = PRODUCT_CODE[product]
        match = re.fullmatch(
            rf"(c4d_\d{{6}}_\d{{6}})_{code}_({band}_v\d+)\.fits\.fz", filename
        )
        if match is None:
            raise ValueError(f"unexpected native product name {filename}")
        key = (int(row["EXPNUM"]), *match.groups())
        if product in groups[key]:
            raise ValueError(f"duplicate {product} for {key}")
        groups[key][product] = row
    visits, incomplete = {}, []
    for (exposure, _, version), group in sorted(groups.items()):
        if group.keys() != PRODUCT_CODE.keys():
            incomplete.append(
                {
                    "exposure_id": exposure,
                    "bundle": version,
                    "missing": sorted(PRODUCT_CODE.keys() - group.keys()),
                }
            )
            continue
        if exposure in visits:
            raise ValueError(
                f"exposure {exposure} has multiple complete versions; pin one explicitly"
            )
        row = group["image"]
        visits[exposure] = {
            "exposure_id": exposure,
            "proposal": row["proposal"],
            "night": row["caldat"],
            "observed_utc": row["dateobs_center"],
            "filter": row["ifilter"],
            "exposure_seconds": row["exposure"],
            "pointing_deg": [row["ra_center"], row["dec_center"]],
            "products": {
                kind: {
                    "filename": Path(meta["archive_filename"]).name,
                    "md5": meta["md5sum"],
                    "bytes": meta["filesize"],
                }
                for kind, meta in sorted(group.items())
            },
        }
    dev_nights = sorted(
        {v["night"] for v in visits.values() if v["proposal"] == PROPOSALS[2021]}
    )
    tuning = set(dev_nights[4::5])
    counts = defaultdict(Counter)
    for visit in visits.values():
        if visit["proposal"] == PROPOSALS[2023]:
            split = "blind_2023"
        else:
            split = "development_night" if visit["night"] in tuning else "train"
        visit["split"] = split
        counts[split][visit["filter"].split()[0]] += 1
    if set(counts) != {"train", "development_night", "blind_2023"} or any(
        set(bands) != BANDS for bands in counts.values()
    ):
        raise ValueError("complete g/r/i/z coverage is required in every night split")
    return {
        "schema": 1,
        "field": "DECaPS-East",
        "archive_as_of": as_of,
        "archive_query": {
            "url": SEARCH,
            "payloads": [search_payload(p) for p in PROPOSALS.values()],
        },
        "excluded_ccds": {"61": "N30 offline"},
        "nights": len({v["night"] for v in visits.values()}),
        "bytes": sum(
            p["bytes"] for v in visits.values() for p in v["products"].values()
        ),
        "counts": counts,
        "incomplete": incomplete,
        "visits": list(visits.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--response", type=Path, action="append", help="Recorded archive JSON responses"
    )
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    responses = (
        [json.loads(path.read_text()) for path in args.response]
        if args.response
        else [query(p) for p in PROPOSALS.values()]
    )
    if len(responses) != len(PROPOSALS) or any(
        len(payload) >= 10001 for payload in responses
    ):
        raise ValueError("need one untruncated metadata response per observing program")
    record = inventory(
        (row for payload in responses for row in payload[1:]), args.as_of.isoformat()
    )
    args.out.write_bytes(
        gzip.compress(
            json.dumps(record, separators=(",", ":"), sort_keys=True).encode(), mtime=0
        )
    )
    print(
        json.dumps(
            {key: record[key] for key in ("counts", "nights", "bytes", "incomplete")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
