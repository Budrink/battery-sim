#!/usr/bin/env python3
"""Supplemental frozen sealed exam r2: cold transfer + A123 206k (if acquired).

Does NOT refit. Opens additional sealed finals beyond r1 warm set.
Reuses helpers from validate_catalog_3d_cuda_final.py.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.battery_models.characterization import first_counter_segment, load as load_mat_trace
from scripts.battery_models.splits import Policy
from scripts.battery_models.sources import digest
from scripts.calibrate_hg2_1rc_cuda import sha256_file
from scripts.export_battery_presets import load_json
from scripts.validate_catalog_3d_cuda_final import eval_case, extract_a123_final, thin_trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--open-final-validation", action="store_true")
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/calibration/catalog-3d-cuda-final-validation-20261122-r2",
    )
    ap.add_argument(
        "--registry-report",
        type=Path,
        default=ROOT / "data/model-registry/reports/catalog-3d-cuda-final-validation-20261122-r2.json",
    )
    ap.add_argument("--skip-cold", action="store_true")
    ap.add_argument("--skip-a123", action="store_true")
    args = ap.parse_args()
    if not args.open_final_validation:
        raise SystemExit("Refusing to open sealed finals without --open-final-validation")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    opened = []
    results = {}

    # -------------------------------------------------------------------------
    # Cold transfer probes (still sealed after r1)
    # -------------------------------------------------------------------------
    if not args.skip_cold:
        # PF 10 C / 0 C LA92
        pf_preset = load_json("examples/contracts/batteries/panasonic-ncr18650pf.json")
        pf_elec = deepcopy(pf_preset["contents"]["electrical"])
        pf_all = load_json("examples/battery-models/panasonic-ncr18650pf-electrical-v2.json")["parameters"]
        pf_shell = load_json("examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json")["parameters"]
        pf_policy = Policy(ROOT / pf_all["split_policy"]["path"], ROOT / pf_all["source"], "panasonic-ncr18650pf")
        pf_h = {k: math.exp(float(v)) for k, v in pf_shell["fixture_log_h"].items()}
        pf_cases = []
        for folder_key, needle in [("10degC", "10degC_LA92_Pan18650PF.mat"), ("0degC", "0degC_LA92_Pan18650PF.mat")]:
            # Require folder segment so "0degC" does not match inside "10degC".
            folder_token = f"/{folder_key}/"
            matches = [
                ROOT / pf_all["source"] / r["path"]
                for r in pf_policy.document["files"]
                if r["role"] == "final_validation"
                and needle in Path(r["path"]).name
                and folder_token in r["path"].replace("\\", "/")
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
            opened.append({"model_id": "panasonic-ncr18650pf", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": "cold_transfer"})
            raw = loadmat(p, simplify_cells=True)["meas"]
            t_raw = np.asarray(raw["Time"], float).reshape(-1)
            ch_raw = np.asarray(raw["Chamber_Temp_degC"], float).reshape(-1)
            a = load_mat_trace(p)
            if np.all(~np.isfinite(ch_raw)):
                # Some cold PF finals store NaN chamber columns; fall back to fixture bath knot.
                bath0 = float(pf_shell["baths_k"][folder_key])
                bath_k = np.full_like(a["time"], bath0, dtype=float)
                chamber_source = f"fixture_baths_k[{folder_key}]"
            else:
                bath_k = np.interp(a["time"], t_raw, ch_raw) + 273.15
                chamber_source = "Chamber_Temp_degC"
            t, curr, meas_k, bath_k = thin_trace(a["time"], a["current"], a["temperature_c"] + 273.15, bath_k)
            eq = float(meas_k[0] - bath_k[0]) if abs(curr[0]) < 0.05 else 0.0
            bath_cal = bath_k + eq
            h = pf_h.get(folder_key, pf_h.get("10degC", pf_h["25degC"]))
            metrics = eval_case(args.binary, pf_preset, pf_elec, t, curr, meas_k, bath_cal, h)
            pf_cases.append({
                "id": p.name,
                "split": "final_validation",
                "domain": "cold_transfer",
                "chamber_source": chamber_source,
                "chamber_init_eq_offset_k": round(eq, 4),
                **metrics,
            })
            print(f"PF cold {p.name}: {metrics['shell_rmse_k']:.3f} K ({chamber_source})", flush=True)
        results["panasonic-ncr18650pf"] = {"cases": pf_cases}

        # 30T LA92 10 C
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
                if r["role"] == "final_validation" and needle in Path(r["path"]).name and f"raw/{folder}/" in r["path"].replace("\\", "/")
            ]
            if not matches:
                continue
            p = matches[0]
            s30_policy.allow_final_validation_read(p)
            opened.append({"model_id": "samsung-inr21700-30t", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": "cold_transfer"})
            seg = first_counter_segment(load_mat_trace(p))
            t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
            metrics = eval_case(args.binary, s30_preset, s30_elec, t, curr, meas_k, None, s30_h)
            s30_cases.append({"id": p.name, "split": "final_validation", "domain": "cold_transfer", **metrics})
            print(f"30T cold {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
        results["samsung-inr21700-30t"] = {"cases": s30_cases}

        # Turnigy LA92 10 C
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
                if r["role"] == "final_validation" and needle in Path(r["path"]).name and f"raw/{folder}/" in r["path"].replace("\\", "/")
            ]
            if not matches:
                continue
            p = matches[0]
            tur_policy.allow_final_validation_read(p)
            opened.append({"model_id": "turnigy-graphene-5000mah-65c", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": "cold_transfer"})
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
            tur_cases.append({"id": p.name, "split": "final_validation", "domain": "cold_transfer", **metrics})
            print(f"Turnigy cold {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
        results["turnigy-graphene-5000mah-65c"] = {"cases": tur_cases}

    # -------------------------------------------------------------------------
    # A123 206k sealed final (requires acquired archive)
    # -------------------------------------------------------------------------
    if not args.skip_a123:
        a123_preset = load_json("examples/contracts/batteries/a123-anr26650m1-b.json")
        a123_elec = deepcopy(a123_preset["contents"]["electrical"])
        a123_shell = load_json("examples/battery-models/a123-anr26650m1-b-shell-response-v1.json")["parameters"]
        a123_h = float(a123_shell["fixture_h_w_m2_k"])
        a123_cases = []
        with tempfile.TemporaryDirectory(prefix="a123_final_r2_") as tmp:
            try:
                # Publisher serial for the 206k physical cell Cycle-0 fresh block is 948
                # (not "206"); 960 is a later Cycle-0 re-characterization without Cap_1Cb/HPPC pair.
                rows = extract_a123_final("206k km case", "948", Path(tmp))
            except FileNotFoundError as exc:
                results["a123-anr26650m1-b"] = {
                    "cases": [],
                    "unavailable": str(exc),
                    "note": "206k km archive still not acquired/verified",
                }
                print(f"A123 final unavailable: {exc}", flush=True)
                rows = []
            if rows:
                opened.append({"model_id": "a123-anr26650m1-b", "path": "raw/3-206k km case.zip", "domain": "in_domain_warm"})
                for r in rows:
                    tr = r["trace"]
                    t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=5400.0)
                    metrics = eval_case(args.binary, a123_preset, a123_elec, t, curr, meas_k, None, a123_h)
                    a123_cases.append({"id": f"206k/{r['family']}", "split": "final_validation", "domain": "in_domain_warm", **metrics})
                    print(f"A123 final 206k/{r['family']}: {metrics['shell_rmse_k']:.3f} K", flush=True)
                results["a123-anr26650m1-b"] = {"cases": a123_cases}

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
            "mean_rmse_k_in_domain_warm": mean_rmse(cases, "in_domain_warm"),
            "worst_rmse_k": float(max((c["shell_rmse_k"] for c in cases), default=float("nan"))),
            "max_energy_residual_j": float(max((c["max_energy_residual_j"] for c in cases), default=0.0)),
        }

    report = {
        "campaign": "catalog-3d-cuda-final-validation-20261122-r2",
        "parent_campaign": "catalog-3d-cuda-final-validation-20261122-r1",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "final_validation_opened": True,
        "parameters_refitted": False,
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "lockbox_statement": (
            "Additional sealed final_validation files were opened for frozen evaluation only. "
            "No parameters were changed after opening. Cold probes are out-of-domain transfer, not a warm pass claim."
        ),
        "opened_files": opened,
        "summary": summary,
        "models": results,
        "limits": [
            "Cold transfer uses the warm-calibrated package without cold-specific refit.",
            "HG2 sealed drive cycles are Charge/PausCycl only; US06/Mixed are development_check (already opened in prior work).",
            "A123 206k requires the acquired Borealis archive; Cycle 0 fresh HPPC/Cap only.",
        ],
    }
    payload = json.dumps(report, indent=2) + "\n"
    (out_dir / "report.json").write_text(payload)
    args.registry_report.parent.mkdir(parents=True, exist_ok=True)
    args.registry_report.write_text(payload)
    (out_dir / "opened-files.json").write_text(json.dumps(opened, indent=2) + "\n")
    print("\n=== FINAL VALIDATION R2 SUMMARY ===")
    for mid, s in summary.items():
        print(
            f"  {mid:32s}: n={s['n_cases']:2d}  cold={s['mean_rmse_k_cold_transfer']}  "
            f"warm={s['mean_rmse_k_in_domain_warm']}  worst={s['worst_rmse_k']}"
        )
    print(f"\nSaved {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
