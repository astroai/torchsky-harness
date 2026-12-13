import csv
import json
from pathlib import Path

from torchsky_harness.subject import sha256


CAMPAIGN = Path(__file__).resolve().parents[1] / "campaigns/continuous_sky"


def test_lmc_pilot_freezes_archive_ids_and_holds_out_whole_visits_across_filters():
    path = CAMPAIGN / "protocol/in/psf_lmc_pilot.json"
    pilot = json.loads(path.read_text())
    source = path.parent / pilot["parent_split"]
    assert sha256(source) == pilot["parent_sha256"]
    parent = json.loads(source.read_text())
    box = pilot["box"]
    assert box in parent["boxes"]
    archive = {}
    for program in pilot["programs"]:
        with (
            CAMPAIGN / f"scripts/refetch/lmc_{int(program)}_nircam_cal.csv"
        ).open() as stream:
            archive.update(
                (row["filename"], row["dataURI"]) for row in csv.DictReader(stream)
            )

    groups = pilot["products"]
    visits = {split: set() for split in groups}
    selected = set()
    exposure = {e["file"]: e for e in parent["exposures"]}
    split = parent["splits"][pilot["parent_split_name"]]
    for phase, filters in groups.items():
        for band, filenames in filters.items():
            dithers = set()
            for filename in filenames:
                row = exposure[filename]
                assert row["filter"] == band and band in pilot["filters"]
                assert (row["detector"], row["pupil"]) == (
                    pilot["detector"],
                    pilot["pupil"],
                )
                assert row["boxes"][str(box["id"])] == pilot["metadata_box_fraction"]
                assert archive[filename] == pilot["product_uri_prefix"] + filename
                assert filename not in selected
                selected.add(filename)
                assert (
                    row["rootname"]
                    in split["heldout" if phase == "evaluation" else "train"]
                )
                dithers.add(row["dither_group"])
                visits[phase].add(row["visit_key"])
            assert (
                len(dithers)
                == len(filenames)
                == {"fit": 14, "development": 4, "evaluation": 3}[phase]
            )
    assert visits["development"] == set(pilot["development_visit_keys"])
    assert visits["fit"].isdisjoint(visits["development"] | visits["evaluation"])
    assert visits["development"].isdisjoint(visits["evaluation"])
    assert len(selected) == 42
