"""Run a frozen PSF comparison recipe and score exports from native tool environments.

Use a trusted local JSON recipe. Relative paths in a recipe and commands are
resolved with the recipe directory as working directory. Each adapter receives
the same input manifest, split, and protocol, plus its own output filename.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

from .score_psf_campaign import (
    INVENTORY,
    BOUNDED_CASE,
    load_inventory,
    read_json,
    required_tracks,
    score_campaign,
)
from torchsky_harness.runner import write_record
from torchsky_harness.subject import sha256


def run_recipe(recipe_path, out, inventory_path=INVENTORY):
    recipe_path = recipe_path.resolve()
    root = recipe_path.parent
    recipe = read_json(recipe_path)
    case, track = recipe["case"], recipe["track"]
    inventory = load_inventory(inventory_path)
    methods = recipe["methods"]
    if not isinstance(methods, dict) or "torchsky" not in methods or len(methods) < 2:
        raise ValueError("require torchsky and at least one comparator command")
    peers = sorted(set(methods) - {"torchsky"})
    for peer in peers:
        row = inventory.get((case, peer))
        if not row or (case, peer) == BOUNDED_CASE or track not in required_tracks(row):
            raise ValueError(f"unregistered external comparison: {case}/{track}/{peer}")
    controls = {
        key: (root / recipe[key]).resolve(strict=True)
        for key in ("input", "split", "protocol")
    }
    reference_path = (root / recipe["reference"]).resolve(strict=True)
    ref = read_json(reference_path)
    if (ref["case"], ref["track"]) != (case, track):
        raise ValueError("reference case or track differs")
    fingerprints = {key: sha256(path) for key, path in controls.items()}
    if any(ref[f"{key}_sha256"] != digest for key, digest in fingerprints.items()):
        raise ValueError("frozen controls differ from evaluator reference")
    versions = read_json(controls["protocol"])["method_versions"]
    if not isinstance(versions, dict) or not all(
        isinstance(versions.get(t), str) and versions[t].strip() for t in methods
    ):
        raise ValueError(
            "freeze the version or revision of each method in protocol.method_versions"
        )
    for tool, command in methods.items():
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) and arg for arg in command)
        ):
            raise ValueError(f"{tool}: command must be an argument array")
        if not {"{input}", "{split}", "{protocol}", "{product}"}.issubset(command):
            raise ValueError(f"{tool}: missing required adapter arguments")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reference_hash = sha256(reference_path)
    execution = {
        "recipe_sha256": sha256(recipe_path),
        "reference_sha256": reference_hash,
        "input_hashes": fingerprints,
        "case": case,
        "track": track,
        "methods": {},
    }
    products = {}
    for tool, command in methods.items():
        directory = out / tool
        directory.mkdir()
        product_path = directory / "product.json"
        tokens = {"{" + key + "}": str(path) for key, path in controls.items()}
        tokens["{product}"] = str(product_path)
        argv = [tokens.get(arg, arg) for arg in command]
        attempt = {"command": argv, "cwd": str(root), "status": "running"}
        execution["methods"][tool] = attempt
        write_record(out / "execution.json", execution)
        start = time.monotonic()
        try:
            with (directory / "process.log").open("wb") as log:
                run = subprocess.run(
                    argv, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=False
                )
            attempt["returncode"] = run.returncode
            if run.returncode != 0:
                raise ValueError(f"adapter exited {run.returncode}, see process.log")
            product = read_json(product_path)
            if (
                product["tool"] != tool
                or product["case"] != case
                or product["version"] != versions[tool]
            ):
                raise ValueError("adapter returned a different tool, version or case")
            attempt["status"] = "exported"
            attempt["product_sha256"] = sha256(product_path)
            products[tool] = str(product_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            attempt.update(status="failed", reason=str(exc))
        finally:
            attempt["wall_seconds"] = time.monotonic() - start
            write_record(out / "execution.json", execution)
        frozen_files = {
            reference_path: reference_hash,
            **{p: fingerprints[k] for k, p in controls.items()},
        }
        if any(
            not path.is_file() or sha256(path) != expected
            for path, expected in frozen_files.items()
        ):
            attempt.update(
                status="failed", reason="an evaluator or shared control file changed"
            )
            write_record(out / "execution.json", execution)
            raise RuntimeError(attempt["reason"])

    reports = {}
    if "torchsky" in products:
        batch = {
            "case": case,
            "track": track,
            "reference": str(reference_path),
            "subject": products["torchsky"],
            "comparators": {p: products[p] for p in peers if p in products},
        }
        batches = [batch] if batch["comparators"] else []
        runs = out / "runs.json"
        write_record(runs, {"batches": batches})
        for peer in peers:
            result = score_campaign(
                inventory_path, runs, case=case, tool=peer, track=track
            )
            reports[peer] = result["comparisons"][0]
    write_record(out / "scores.json", reports)
    return len(reports) == len(peers) and all(
        r["status"] == "scored" for r in reports.values()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args(argv)
    try:
        return 0 if run_recipe(args.recipe, args.out, args.inventory) else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
