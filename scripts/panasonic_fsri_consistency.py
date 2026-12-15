#!/usr/bin/env python3
"""Check cell identity independently of FSRI apparatus and calibration scores.

Model IDs are labels, not evidence that two parameter sets agree. Historical
experiments remain readable. A fixture candidate may retain its explicitly
discretized geometry/vent routes, but may not silently change the cell's
thermal, electrical, conversion or shell material laws.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_CELL = ROOT / "examples/contracts/batteries/panasonic-ncr18650b.json"


def signature(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def cell_laws(model):
    return {key: model[key] for key in ("contents", "shell")}


def differences(expected, actual, path=""):
    if isinstance(expected, dict) and isinstance(actual, dict):
        result = []
        for key in sorted(expected.keys() | actual.keys()):
            name = f"{path}/{key}"
            if key not in expected or key not in actual:
                result.append({"path": name, "catalog": expected.get(key), "experiment": actual.get(key)})
            else:
                result.extend(differences(expected[key], actual[key], name))
        return result
    if expected == actual:
        return []
    return [{"path": path, "catalog": expected, "experiment": actual}]


def routed_vent_laws(experiment, canonical):
    expected = {vent["port_suffix"]: {k: v for k, v in vent["channel"].items() if k != "area_m2"}
                for vent in canonical["vents"]}
    batteries = {b["id"] for b in experiment["assembly"]["batteries"]}
    result = []
    for channel in experiment["assembly"]["gas_network"]["channels"]:
        port = channel.get("port_id", "")
        battery, _, suffix = port.partition(":")
        if channel.get("kind") != "rupture" or battery not in batteries:
            continue
        law = expected.get(suffix)
        actual = {k: channel.get(k) for k in law} if law else {}
        result.append((channel, law, differences(law, actual) if law else [{"path": "/port_id", "experiment": port}]))
    return result


def audit(experiment, canonical):
    models = experiment["battery_models"]
    entries = []
    for model in models:
        delta = differences(cell_laws(canonical), cell_laws(model))
        entries.append({
            "id": model["id"], "revision": model["revision"],
            "cell_laws_match": not delta, "cell_law_differences": delta,
            "same_catalog_identity": (model["id"], model["revision"]) ==
                                     (canonical["id"], canonical["revision"]),
            "geometry_matches": model["geometry"] == canonical["geometry"],
            "declared_vents_match": model.get("vents", []) == canonical.get("vents", []),
        })
    lock = experiment.get("metadata", {}).get("cell_model_lock")
    routed = routed_vent_laws(experiment, canonical)
    vent_match = all(not delta for _, _, delta in routed) and all(
        e["declared_vents_match"] or bool(routed) for e in entries)
    models_by_id = {(m["id"], m["revision"]): m for m in models}
    routed_ports = {channel["port_id"] for channel, _, _ in routed}
    for battery in experiment["assembly"]["batteries"]:
        model = models_by_id[(battery["model_id"], battery["model_revision"])]
        if model.get("vents", []) != canonical["vents"]:
            vent_match &= all(battery["id"] + ":" + vent["port_suffix"] in routed_ports
                              for vent in canonical["vents"])
    return {
        "canonical_id": canonical["id"], "canonical_revision": canonical["revision"],
        "canonical_cell_laws_sha256": signature(cell_laws(canonical)),
        "models": entries,
        "cell_laws_match": bool(entries) and all(e["cell_laws_match"] for e in entries),
        "vent_laws_match": vent_match,
        "routed_vent_count": len(routed),
        "routed_vent_mismatch_count": sum(bool(delta) for _, _, delta in routed),
        "routed_vent_difference_examples": [{"channel": ch["id"], "differences": delta}
                                             for ch, _, delta in routed if delta][:3],
        "lock_matches_current_catalog": bool(lock) and
            lock.get("cell_laws_sha256") == signature(cell_laws(canonical)) and
            lock.get("vent_laws_sha256") == signature(canonical["vents"]),
        "calibrated": False, "independent_validation": False,
        "scope": "Parameter consistency only; geometry, gas transport and experiment agreement require separate checks.",
    }


def require_frozen_cell(experiment, canonical):
    report = audit(experiment, canonical)
    if not report["cell_laws_match"]:
        paths = [d["path"] for m in report["models"] for d in m["cell_law_differences"]]
        raise ValueError("FSRI candidate changes canonical Panasonic cell laws: " + ", ".join(paths))
    if not report["lock_matches_current_catalog"]:
        raise ValueError("FSRI cell lock is missing or belongs to a different catalog profile")
    if not report["vent_laws_match"]:
        raise ValueError("FSRI candidate changes canonical Panasonic vent laws")
    return report


def prepare_fixture(seed, canonical, source_name):
    """Keep the learned apparatus; explicitly replace cell laws, never scores/state.

    Geometry and routed cap areas stay with the fixture; pressure, softening
    and opening laws come from the same catalog cell. The different
    revision makes that adaptation visible instead of impersonating a catalog
    file with the same id/revision. This is a fresh-from-zero candidate only.
    """
    result = copy.deepcopy(seed)
    if len(result["battery_models"]) != 1:
        raise ValueError("Expected the retained single-model FSRI fixture")
    model = result["battery_models"][0]
    old_identity = (model["id"], model["revision"])
    old_geometry = copy.deepcopy(model["geometry"])
    old_vents = copy.deepcopy(model.get("vents", []))
    for key in ("contents", "shell"):
        model[key] = copy.deepcopy(canonical[key])
    model["id"] = canonical["id"]
    model["revision"] = canonical["revision"] + "-fsri-geometry"
    model["provenance"] = {
        "status": "mixed",
        "notes": "Frozen catalog Panasonic cell laws; retained FSRI mesh geometry and explicit routed cap apertures. Candidate, not a qualified catalog-equivalent fixture.",
    }
    for battery in result["assembly"]["batteries"]:
        if (battery["model_id"], battery["model_revision"]) != old_identity:
            raise ValueError("Unexpected battery model mapping")
        battery["model_id"], battery["model_revision"] = model["id"], model["revision"]
    routed = routed_vent_laws(result, canonical)
    if not routed and not old_vents:
        raise ValueError("Fixture has no routed or declared battery vents")
    for channel, law, _ in routed:
        if law is None:
            raise ValueError("Fixture rupture has no corresponding canonical vent: " + channel["id"])
        channel.update(copy.deepcopy(law))
    if old_vents:
        model["vents"] = copy.deepcopy(canonical["vents"])
    meta = result.setdefault("metadata", {})
    meta["cell_model_lock"] = {
        "canonical_id": canonical["id"], "canonical_revision": canonical["revision"],
        "cell_laws_sha256": signature(cell_laws(canonical)),
        "vent_laws_sha256": signature(canonical["vents"]),
        "canonical_model_sha256": signature(canonical),
        "seed": source_name, "seed_sha256": signature(seed),
        "geometry_adaptation": {"retained": old_geometry, "catalog": canonical["geometry"]},
        "vent_adaptation": {"retained_model_vents": old_vents,
                            "catalog_model_vents": canonical.get("vents", []),
                            "scope": "Routed areas/destinations retained; pressure, softening, valve and opening law replaced with canonical cell values. Geometry equivalence requires separate qualification."},
    }
    meta["calibration_status"] = "CANDIDATE: frozen catalog Panasonic; FSRI apparatus requires fresh qualification"
    for key in ("calibrated", "validation_passed", "full_warmup_validation"):
        meta[key] = False
    result["name"] = "FSRI30 / frozen catalog Panasonic / apparatus candidate"
    result["provenance"] = {"status": "mixed", "notes": meta["calibration_status"]}
    require_frozen_cell(result, canonical)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--catalog-cell", type=Path, default=CATALOG_CELL)
    parser.add_argument("--prepare", type=Path, help="Create a NEW fixture candidate; never overwrites an input")
    parser.add_argument("--require-frozen", action="store_true")
    args = parser.parse_args()
    canonical = json.loads(args.catalog_cell.read_text())
    experiment = json.loads(args.experiment.read_text())
    if args.prepare:
        experiment = prepare_fixture(experiment, canonical, str(args.experiment))
        with args.prepare.open("x") as stream:
            json.dump(experiment, stream, indent=2, allow_nan=False)
            stream.write("\n")
    report = require_frozen_cell(experiment, canonical) if args.require_frozen else audit(experiment, canonical)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
