#!/usr/bin/env python3
"""Frozen sealed exam r3: re-score cold transfer after PF harness fixes.

Does NOT refit. Reopens the same sealed cold finals as r2 with corrected PF
windowing/chamber policy. Preserves r2 artifacts untouched. Turnigy 0 C remains
an out-of-domain probe (no chamber column; prior cold-shell already failed).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.battery_models.characterization import first_counter_segment, load as load_mat_trace
from scripts.battery_models.splits import Policy
from scripts.battery_models.sources import digest
from scripts.calibrate_hg2_1rc_cuda import sha256_file
from scripts.export_battery_presets import load_json
from scripts.validate_catalog_3d_cuda_final import (
    eval_case,
    name_has_temp_token,
    prepare_pf_thermal_trace,
    thin_trace,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--open-final-validation", action="store_true")
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/calibration/catalog-3d-cuda-final-validation-20261122-r3",
    )
    ap.add_argument(
        "--registry-report",
        type=Path,
        default=ROOT / "data/model-registry/reports/catalog-3d-cuda-final-validation-20261122-r3.json",
    )
    args = ap.parse_args()
    if not args.open_final_validation:
        raise SystemExit("Refusing to open sealed finals without --open-final-validation")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    opened = []
    results = {}

    # PF 10/0 C LA92 — drive-aligned + NaN-chamber fixture without warm eq lock
    pf_preset = load_json("examples/contracts/batteries/panasonic-ncr18650pf.json")
    pf_elec = deepcopy(pf_preset["contents"]["electrical"])
    pf_all = load_json("examples/battery-models/panasonic-ncr18650pf-electrical-v2.json")["parameters"]
    pf_shell = load_json("examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json")["parameters"]
    pf_policy = Policy(ROOT / pf_all["split_policy"]["path"], ROOT / pf_all["source"], "panasonic-ncr18650pf")
    pf_h = {k: math.exp(float(v)) for k, v in pf_shell["fixture_log_h"].items()}
    pf_cases = []
    for folder_key, needle in [("10degC", "10degC_LA92_Pan18650PF.mat"), ("0degC", "0degC_LA92_Pan18650PF.mat")]:
        matches = [
            ROOT / pf_all["source"] / r["path"]
            for r in pf_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder_key in Path(r["path"]).parts
            and "US06" not in r["path"]
            and "HWFET" not in r["path"]
            and "UDDS" not in r["path"]
            and "NN" not in r["path"]
            and "Trise" not in r["path"]
        ]
        if not matches:
            continue
        p = matches[0]
        pf_policy.allow_final_validation_read(p)
        opened.append(
            {
                "model_id": "panasonic-ncr18650pf",
                "path": str(p.relative_to(ROOT)),
                "sha256": digest(p),
                "domain": "cold_transfer",
            }
        )
        prep = prepare_pf_thermal_trace(p, float(pf_shell["baths_k"][folder_key]))
        h = pf_h.get(folder_key, pf_h.get("10degC", pf_h["25degC"]))
        metrics = eval_case(
            args.binary,
            pf_preset,
            pf_elec,
            prep["t"],
            prep["curr"],
            prep["meas_k"],
            prep["bath_cal_k"],
            h,
        )
        source = (
            prep["chamber_source"]
            if prep["chamber_source"] == "Chamber_Temp_degC"
            else f"{prep['chamber_source']}[{folder_key}]"
        )
        pf_cases.append(
            {
                "id": p.name,
                "split": "final_validation",
                "domain": "cold_transfer",
                "chamber_source": source,
                "chamber_init_eq_offset_k": prep["chamber_init_eq_offset_k"],
                "eq_offset_applied_k": prep["eq_offset_applied_k"],
                "eq_policy": prep["eq_policy"],
                "drive_aligned_pre_s": prep["drive_aligned_pre_s"],
                **metrics,
            }
        )
        print(
            f"PF cold {p.name}: {metrics['shell_rmse_k']:.3f} K ({source}, eq={prep['eq_policy']})",
            flush=True,
        )
    results["panasonic-ncr18650pf"] = {"cases": pf_cases}

    # 30T regression
    s30_preset = load_json("examples/contracts/batteries/samsung-inr21700-30t.json")
    s30_elec = deepcopy(s30_preset["contents"]["electrical"])
    s30_all = load_json("examples/battery-models/samsung-inr21700-30t-electrical-v2.json")["parameters"]
    s30_shell = load_json("examples/battery-models/samsung-inr21700-30t-chamber-shell-response-v1.json")["parameters"]
    s30_policy = Policy(ROOT / s30_all["split_policy"]["path"], ROOT / s30_all["source"], "samsung-inr21700-30t")
    s30_h = math.exp(float(s30_shell["thermal_parameters"][2]))
    s30_cases = []
    for folder, needle in [("10degC", "LA92_10degC"), ("0degC", "LA92_0degC")]:
        matches = [
            ROOT / s30_all["source"] / r["path"]
            for r in s30_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder in Path(r["path"]).parts
        ]
        if not matches:
            continue
        p = matches[0]
        s30_policy.allow_final_validation_read(p)
        opened.append(
            {
                "model_id": "samsung-inr21700-30t",
                "path": str(p.relative_to(ROOT)),
                "sha256": digest(p),
                "domain": "cold_transfer",
            }
        )
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
        metrics = eval_case(args.binary, s30_preset, s30_elec, t, curr, meas_k, None, s30_h)
        s30_cases.append({"id": p.name, "split": "final_validation", "domain": "cold_transfer", **metrics})
        print(f"30T cold {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
    results["samsung-inr21700-30t"] = {"cases": s30_cases}

    # Turnigy: 10 C scored; 0 C retained as unqualified boundary probe (no chamber)
    tur_preset = load_json("examples/contracts/batteries/turnigy-graphene-5000mah-65c.json")
    tur_elec = deepcopy(tur_preset["contents"]["electrical"])
    tur_src = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-electrical-v2.json")
    tur_src = tur_src.get("parameters", tur_src)
    tur_shell = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json")["parameters"]
    tur_policy = Policy(ROOT / tur_src["split_policy"]["path"], ROOT / tur_src["source"], "turnigy-graphene-5000mah-65c")
    tur_g = math.exp(float(tur_shell["parameters"][2]))
    tur_cases = []
    for folder, needle in [("10 degC", "LA92_10degC"), ("0 degC", "LA92_0degC")]:
        matches = [
            ROOT / tur_src["source"] / r["path"]
            for r in tur_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder in Path(r["path"]).parts
        ]
        if not matches:
            continue
        p = matches[0]
        tur_policy.allow_final_validation_read(p)
        opened.append(
            {
                "model_id": "turnigy-graphene-5000mah-65c",
                "path": str(p.relative_to(ROOT)),
                "sha256": digest(p),
                "domain": "cold_transfer",
            }
        )
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
        metrics = eval_case(
            args.binary,
            tur_preset,
            tur_elec,
            t,
            curr,
            meas_k,
            None,
            10.0,
            pouch_broad_face_only=True,
            explicit_total_boundary_g=tur_g,
        )
        note = None
        if folder == "0 degC":
            note = (
                "No Chamber_Temp column; measured shell rises ~23 K while sibling 10 C LA92 "
                "stays isothermal under similar ∫I². Warm Gbath + constant T0 bath cannot close "
                "the energy budget; prior cold-shell 0 C objective already ~10 K. Boundary unqualified."
            )
        row = {"id": p.name, "split": "final_validation", "domain": "cold_transfer", **metrics}
        if note:
            row["boundary_note"] = note
            row["boundary_qualified"] = False
        tur_cases.append(row)
        print(f"Turnigy cold {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
    results["turnigy-graphene-5000mah-65c"] = {"cases": tur_cases}

    def mean_rmse(cases, domain=None):
        vals = [c["shell_rmse_k"] for c in cases if domain is None or c.get("domain") == domain]
        return float(np.mean(vals)) if vals else None

    summary = {}
    for mid, block in results.items():
        cases = block.get("cases", [])
        summary[mid] = {
            "n_cases": len(cases),
            "mean_rmse_k_all": mean_rmse(cases),
            "mean_rmse_k_cold_transfer": mean_rmse(cases, "cold_transfer"),
            "worst_rmse_k": float(max((c["shell_rmse_k"] for c in cases), default=float("nan"))),
            "max_energy_residual_j": float(max((c.get("max_energy_residual_j", 0.0) for c in cases), default=0.0)),
        }

    report = {
        "campaign": "catalog-3d-cuda-final-validation-20261122-r3",
        "parent_campaign": "catalog-3d-cuda-final-validation-20261122-r2",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "final_validation_opened": True,
        "parameters_refitted": False,
        "harness_fix": {
            "pf_drive_aligned_pre_s": 120.0,
            "pf_reject_eq_offset_abs_gt_k": 5.0,
            "pf_nan_chamber_uses_fixture_bath": True,
            "name_token_avoids_0degC_subset_of_10degC": True,
        },
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "lockbox_statement": (
            "Same sealed cold finals as r2, re-evaluated with corrected PF input window/chamber "
            "policy only. No parameters changed. Turnigy 0 C remains boundary-unqualified."
        ),
        "opened_files": opened,
        "summary": summary,
        "models": results,
        "limits": [
            "Cold transfer uses the warm-calibrated package without cold-specific refit.",
            "PF cold files: Chamber_Temp all-NaN → fixture baths_k; eq-offset rejected if |ΔT|>5 K.",
            "Turnigy has no chamber column; 0 C rise vs 10 C isothermal sibling leaves bath unqualified.",
        ],
    }
    payload = json.dumps(report, indent=2) + "\n"
    (out_dir / "report.json").write_text(payload)
    args.registry_report.parent.mkdir(parents=True, exist_ok=True)
    args.registry_report.write_text(payload)
    (out_dir / "opened-files.json").write_text(json.dumps(opened, indent=2) + "\n")
    print("\n=== FINAL VALIDATION R3 SUMMARY ===")
    for mid, s in summary.items():
        print(f"  {mid:32s}: n={s['n_cases']:2d}  cold={s['mean_rmse_k_cold_transfer']}  worst={s['worst_rmse_k']}")
    print(f"\nSaved {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
