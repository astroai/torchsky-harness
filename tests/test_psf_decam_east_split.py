"""Contracts for a season holdout after the full-plane DECaPS-East pilot."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

from benchmarks import audit_psf_decam_east_split as split

PROTOCOL = Path(__file__).resolve().parents[1] / "campaigns/continuous_sky/protocol/in"
INVENTORY = PROTOCOL / "psf_decam_east_20261205.json.gz"
PILOT = PROTOCOL / "psf_decam_full_plane_pilot.json"
FROZEN_AUDIT = PROTOCOL / "psf_decam_east_20261213_split_audit.json"


def visit(exposure_id, night, historical_split=None):
    return {
        "exposure_id": exposure_id,
        "night": night,
        "filter": "r DECam",
        "split": historical_split,
        "products": {
            kind: {
                "md5": f"{10 * exposure_id + i:032x}",
                "filename": f"c4d_{exposure_id}_{kind}.fits.fz",
                "bytes": 100,
            }
            for i, kind in enumerate(split.PRODUCT_CODE)
        },
    }


def manifest(*visits):
    return {"schema": 1, "field": "DECaPS-East", "visits": list(visits)}


@pytest.fixture
def records():
    inventory = manifest(
        visit(1, "2021-03-01", "train"),
        visit(2, "2021-03-02", "development_night"),
        visit(3, "2023-03-01", "blind_2023"),
        visit(4, "2023-03-01", "blind_2023"),
        visit(5, "2023-03-02", "blind_2023"),
        visit(6, "2023-03-02", "blind_2023"),
        visit(7, "2023-03-03", "blind_2023"),
    )
    inventory["excluded_ccds"] = {"61": "offline"}
    pilot = manifest(deepcopy(inventory["visits"][2]))
    return inventory, [("pilot", pilot, {})]


def run_cli(monkeypatch, inventory, pilot, audit, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_psf_decam_east_split",
            "--inventory",
            str(inventory),
            "--pilot",
            str(pilot),
            "--audit-out",
            str(audit),
            *map(str, args),
        ],
    )
    split.main()


def test_real_cohort_reproduces_frozen_audit(monkeypatch, tmp_path):
    audit_path = tmp_path / "audit.json"
    run_cli(monkeypatch, INVENTORY, PILOT, audit_path)
    assert audit_path.read_bytes() == FROZEN_AUDIT.read_bytes()
    audit = json.loads(audit_path.read_bytes())
    candidates = audit["derived_splits"]["blind_candidates"]
    assert (candidates["exposures"], candidates["nights"]) == (792, 37)
    assert candidates["bands"] == {"g": 199, "i": 198, "r": 199, "z": 196}
    assert list(audit["quarantined_nights"]) == ["2023-03-03"]
    night = audit["quarantined_nights"]["2023-03-03"]
    assert night["declared_exposure_ids"] == [1179801, 1179803]
    assert len(night["exposure_ids"]) == 24
    checks = audit["product_hash_audit"]
    assert checks["distinct_inventory_hashes"] == checks["inventory_products"] == 5121
    assert checks["cross_split_matches"] == checks["candidate_declared_matches"] == 0


@pytest.mark.parametrize("role", ["seen", "calibration", "tuning"])
def test_additional_declarations_exclude_whole_nights(records, role):
    inventory, declarations = records
    declarations.append((role, manifest({"exposure_id": 5}), {}))
    audit, candidates = split.derive_split(inventory, declarations)
    assert set(candidates) == {7}
    assert audit["quarantined_nights"]["2023-03-02"] == {
        "declared_exposure_ids": [5],
        "exposure_ids": [5, 6],
    }


@pytest.mark.parametrize("inventory_index", [0, 1, 3])
def test_rejects_hashes_shared_across_splits_and_product_kinds(
    records, inventory_index
):
    inventory, declarations = records
    visits = inventory["visits"]
    visits[4]["products"]["wtmap"]["md5"] = visits[inventory_index]["products"][
        "dqmask"
    ]["md5"]
    with pytest.raises(ValueError, match="crosses derived splits"):
        split.derive_split(inventory, declarations)


def test_checks_external_declaration_by_night_and_hash(records):
    inventory, declarations = records
    external = visit(8, "2023-03-02")
    declarations.append(("calibration", manifest(external), {}))
    audit, candidates = split.derive_split(inventory, declarations)
    assert set(candidates) == {7}
    assert audit["quarantined_nights"]["2023-03-02"]["declared_exposure_ids"] == [8]

    external["products"]["image"]["md5"] = candidates[7]["products"]["image"]["md5"]
    with pytest.raises(
        ValueError, match="shares product hash .* with declared exposures"
    ):
        split.derive_split(inventory, declarations)


def test_rejects_conflicting_pilot_metadata_and_inventory_nights(records):
    inventory, declarations = records
    pilot = declarations[0][1]
    product = pilot["visits"][0]["products"]["image"]
    product["bytes"] += 1
    with pytest.raises(ValueError, match="pilot identity differs"):
        split.derive_split(inventory, declarations)
    product["bytes"] -= 1
    inventory["visits"][4]["night"] = inventory["visits"][0]["night"]
    with pytest.raises(ValueError, match="spans multiple original splits"):
        split.derive_split(inventory, declarations)


@pytest.mark.parametrize("selection", [[], [4], [1], [2], [99], [7, 7], [True], ["7"]])
def test_rejects_ineligible_or_malformed_selection(records, selection):
    _, candidates = split.derive_split(*records)
    with pytest.raises(ValueError):
        split.select_blind_exposures(selection, candidates)


def test_cli_stage_manifest_pins_exact_selection_and_products(
    monkeypatch, tmp_path, records
):
    inventory, declarations = records
    inventory_path, pilot, selection, audit, stage = (
        tmp_path / name
        for name in (
            "inventory.json",
            "pilot.json",
            "ids.json",
            "audit.json",
            "stage.json",
        )
    )
    inventory_path.write_bytes(split.json_bytes(inventory))
    pilot.write_bytes(split.json_bytes(declarations[0][1]))
    selection.write_text("[7, 5]\n")
    run_cli(
        monkeypatch,
        inventory_path,
        pilot,
        audit,
        "--selection",
        selection,
        "--stage-manifest",
        stage,
    )
    result = json.loads(stage.read_bytes())
    assert result["excluded_ccds"] == inventory["excluded_ccds"]
    assert result["visits"] == [inventory["visits"][4], inventory["visits"][6]]
    assert (
        result["split_audit_sha256"] == hashlib.sha256(audit.read_bytes()).hexdigest()
    )
    proposed = json.loads(audit.read_bytes())["proposed_selection"]
    assert proposed["exposure_ids"] == [5, 7]
    assert proposed["sha256"] == hashlib.sha256(selection.read_bytes()).hexdigest()

    # Selecting one visit leaves its same-night neighbor in the blind pool.
    assert (
        json.loads(audit.read_bytes())["derived_splits"]["blind_candidates"][
            "exposures"
        ]
        == 3
    )

    original_audit = audit.read_bytes()
    original_stage = stage.read_bytes()
    selection.write_text("[4, 5]\n")
    with pytest.raises(SystemExit, match="2"):
        run_cli(
            monkeypatch,
            inventory_path,
            pilot,
            audit,
            "--selection",
            selection,
            "--stage-manifest",
            stage,
        )
    assert (audit.read_bytes(), stage.read_bytes()) == (original_audit, original_stage)

    original_inventory = inventory_path.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        run_cli(monkeypatch, inventory_path, pilot, inventory_path)
    assert inventory_path.read_bytes() == original_inventory
