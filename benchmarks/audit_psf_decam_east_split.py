"""Derive and check a DECaPS-East season holdout from frozen archive metadata."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from benchmarks.inventory_psf_decam_east import BANDS, PRODUCT_CODE

FIELD = "DECaPS-East"
ORIGINAL_SPLITS = {"train", "development_night", "blind_2023"}
SEEN_ROLES = {"seen", "calibration", "tuning"}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def read_source(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key}")
            result[key] = value
        return result

    contents = path.read_bytes()
    source = {"file": path.name, "sha256": hashlib.sha256(contents).hexdigest()}
    if contents.startswith(b"\x1f\x8b"):
        contents = gzip.decompress(contents)
    return json.loads(contents, object_pairs_hook=unique_keys), source


def exposure_index(manifest, label):
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema")) is not int
        or manifest["schema"] != 1
        or manifest.get("field") != FIELD
        or not isinstance(manifest.get("visits"), list)
        or not manifest["visits"]
    ):
        raise ValueError(
            f"{label}: expected a nonempty schema-1 {FIELD} visit manifest"
        )
    visits = {}
    for visit in manifest["visits"]:
        exposure_id = visit.get("exposure_id") if isinstance(visit, dict) else None
        if type(exposure_id) is not int or exposure_id <= 0 or exposure_id in visits:
            raise ValueError(f"{label}: invalid or duplicate exposure ID {exposure_id}")
        visits[exposure_id] = visit
    return visits


def night_of(visit):
    night = visit.get("night")
    try:
        canonical = date.fromisoformat(night).isoformat()
    except (TypeError, ValueError):
        canonical = None
    if canonical is None or canonical != night:
        raise ValueError(
            f"exposure {visit['exposure_id']}: invalid observing night {night}"
        )
    return night


def band_of(visit):
    filter_name = visit.get("filter")
    band = filter_name.split(maxsplit=1) if isinstance(filter_name, str) else []
    if not band or band[0] not in BANDS:
        raise ValueError(f"exposure {visit['exposure_id']}: invalid filter")
    return band[0]


def product_identities(visit):
    products = visit.get("products")
    exposure_id = visit["exposure_id"]
    if not isinstance(products, dict) or products.keys() != PRODUCT_CODE.keys():
        raise ValueError(f"exposure {exposure_id}: need image, dqmask and wtmap")
    identities = {}
    for kind, meta in products.items():
        if not isinstance(meta, dict):
            raise ValueError(f"exposure {exposure_id}: invalid {kind} product metadata")
        checksum, filename, size = (
            meta.get("md5"),
            meta.get("filename"),
            meta.get("bytes"),
        )
        if (
            not isinstance(checksum, str)
            or re.fullmatch(r"[0-9a-f]{32}", checksum) is None
            or not isinstance(filename, str)
            or re.fullmatch(r"c4d_[a-zA-Z0-9_]+\.fits\.fz", filename) is None
            or type(size) is not int
            or size <= 0
        ):
            raise ValueError(f"exposure {exposure_id}: invalid {kind} product identity")
        identities[kind] = (checksum, filename, size)
    return identities


def summarize(visits):
    return {
        "exposures": len(visits),
        "nights": len({visit["night"] for visit in visits}),
        "bands": dict(Counter(band_of(visit) for visit in visits)),
        "products": sum(len(visit["products"]) for visit in visits),
        "compressed_bytes": sum(
            product["bytes"]
            for visit in visits
            for product in visit["products"].values()
        ),
        "exposure_ids_sha256": hashlib.sha256(
            json_bytes(sorted(visit["exposure_id"] for visit in visits))
        ).hexdigest(),
    }


def derive_split(inventory, declarations):
    """Return an audit and the eligible rows from categorized exposure declarations."""
    visits = exposure_index(inventory, "inventory")
    products = {}
    original_nights = {}
    original = defaultdict(list)
    for exposure_id, visit in visits.items():
        night = night_of(visit)
        split = visit.get("split")
        if not isinstance(split, str) or split not in ORIGINAL_SPLITS:
            raise ValueError(f"exposure {exposure_id}: invalid original split {split}")
        if original_nights.setdefault(night, split) != split:
            raise ValueError(f"observing night {night} spans multiple original splits")
        original[split].append(visit)
        products[exposure_id] = product_identities(visit)
    if set(original) != ORIGINAL_SPLITS:
        raise ValueError("inventory must contain all three original splits")

    seen_nights = defaultdict(set)
    declared_hashes = defaultdict(set)
    declaration_records = []
    declared_nights = {}
    for role, manifest, source in declarations:
        if role not in SEEN_ROLES | {"pilot"}:
            raise ValueError(f"invalid exposure declaration role {role}")
        declared = exposure_index(manifest, role)
        for exposure_id, visit in declared.items():
            archived = visits.get(exposure_id)
            if archived is not None and role != "pilot":
                visit = {**archived, **visit}
            night = night_of(visit)
            if archived is not None and archived["night"] != night:
                raise ValueError(
                    f"exposure {exposure_id}: declared night differs from inventory"
                )
            if declared_nights.setdefault(exposure_id, night) != night:
                raise ValueError(f"exposure {exposure_id}: conflicting declared nights")
            identities = product_identities(visit)
            if role == "pilot" and (
                archived is None
                or identities != products[exposure_id]
                or visit.get("filter") != archived["filter"]
            ):
                raise ValueError(
                    f"exposure {exposure_id}: pilot identity differs from inventory"
                )
            seen_nights[night].add(exposure_id)
            for digest, _, _ in identities.values():
                declared_hashes[digest].add(exposure_id)
        declaration_records.append(
            {**source, "role": role, "exposure_ids": sorted(declared)}
        )
    if sum(role == "pilot" for role, _, _ in declarations) != 1:
        raise ValueError("exactly one pilot declaration is required")

    derived = {
        "train": [],
        "development_night": [],
        "quarantine": [],
        "blind_candidates": [],
    }
    hash_owners = {}
    for exposure_id, visit in sorted(visits.items()):
        split = visit["split"]
        if split == "blind_2023":
            split = (
                "quarantine" if visit["night"] in seen_nights else "blind_candidates"
            )
        derived[split].append(visit)
        for digest, _, _ in products[exposure_id].values():
            prior_split, prior_id = hash_owners.setdefault(digest, (split, exposure_id))
            if split != prior_split:
                raise ValueError(
                    f"product hash {digest} crosses derived splits: "
                    f"{prior_split} exposure {prior_id} and "
                    f"{split} exposure {exposure_id}"
                )
            if split == "blind_candidates" and digest in declared_hashes:
                raise ValueError(
                    f"blind candidate exposure {exposure_id} shares product hash {digest} "
                    f"with declared exposures {sorted(declared_hashes[digest])}"
                )
    if not derived["blind_candidates"]:
        raise ValueError(
            "no blind candidates remain after quarantining declared nights"
        )

    quarantined = defaultdict(list)
    for visit in derived["quarantine"]:
        quarantined[visit["night"]].append(visit["exposure_id"])
    audit = {
        "schema": 1,
        "field": FIELD,
        "original_splits": {split: summarize(rows) for split, rows in original.items()},
        "derived_splits": {split: summarize(rows) for split, rows in derived.items()},
        "declared_exposures": declaration_records,
        "quarantined_nights": {
            night: {
                "declared_exposure_ids": sorted(seen_nights[night]),
                "exposure_ids": ids,
            }
            for night, ids in sorted(quarantined.items())
        },
        "product_hash_audit": {
            "algorithm": "archive MD5",
            "inventory_products": sum(len(bundle) for bundle in products.values()),
            "distinct_inventory_hashes": len(hash_owners),
            "distinct_declared_hashes": len(declared_hashes),
            "cross_split_matches": 0,
            "candidate_declared_matches": 0,
        },
    }
    return audit, {visit["exposure_id"]: visit for visit in derived["blind_candidates"]}


def select_blind_exposures(selection, candidates):
    if not isinstance(selection, list) or not selection:
        raise ValueError("selection must be a nonempty JSON array of exposure IDs")
    for exposure_id in selection:
        if type(exposure_id) is not int or exposure_id <= 0:
            raise ValueError(f"invalid proposed exposure ID {exposure_id}")
    if len(set(selection)) != len(selection):
        raise ValueError("duplicate exposure IDs in proposed blind selection")
    ineligible = set(selection) - candidates.keys()
    if ineligible:
        raise ValueError(
            f"proposed exposures outside the derived blind split: {sorted(ineligible)}"
        )
    return [candidates[exposure_id] for exposure_id in sorted(selection)]


def write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(value))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument(
        "--seen", nargs=2, action="append", default=[], metavar=("ROLE", "PATH")
    )
    parser.add_argument(
        "--selection", type=Path, help="JSON array of proposed blind exposure IDs"
    )
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument(
        "--stage-manifest", type=Path, help="Write verified rows for mosaic staging"
    )
    args = parser.parse_args()
    if args.stage_manifest and not args.selection:
        parser.error("--stage-manifest requires --selection")

    declarations = [
        ("pilot", args.pilot),
        *((role, Path(path)) for role, path in args.seen),
    ]
    inputs = [args.inventory, *(path for _, path in declarations)]
    if args.selection:
        inputs.append(args.selection)
    outputs = (
        [args.audit_out, args.stage_manifest]
        if args.stage_manifest
        else [args.audit_out]
    )
    output_paths = {path.resolve() for path in outputs}
    if len(output_paths) != len(outputs) or output_paths & {
        path.resolve() for path in inputs
    }:
        parser.error("outputs must be distinct and separate from all inputs")

    try:
        inventory, inventory_source = read_source(args.inventory)
        audit, candidates = derive_split(
            inventory, [(role, *read_source(path)) for role, path in declarations]
        )
        audit["inventory"] = inventory_source
        if args.selection:
            selection, selection_source = read_source(args.selection)
            rows = select_blind_exposures(selection, candidates)
            audit["proposed_selection"] = {
                **selection_source,
                **summarize(rows),
                "exposure_ids": [visit["exposure_id"] for visit in rows],
            }
        stage = None
        if args.stage_manifest:
            excluded_ccds = inventory.get("excluded_ccds")
            if not isinstance(excluded_ccds, dict) or any(
                re.fullmatch(r"[1-9]|[1-5][0-9]|6[0-2]", chip) is None
                for chip in excluded_ccds
            ):
                raise ValueError("inventory has an invalid excluded CCD roster")
            stage = {
                "schema": 1,
                "field": FIELD,
                "excluded_ccds": excluded_ccds,
                "split_audit_sha256": hashlib.sha256(json_bytes(audit)).hexdigest(),
                "visits": rows,
            }
        write_json(args.audit_out, audit)
        if stage is not None:
            write_json(args.stage_manifest, stage)
    except (OSError, EOFError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
