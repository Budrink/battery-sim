#!/usr/bin/env python3
"""Calibrate HG2 single-cell runaway chemistry directly on the native CUDA core.

Zero Python ODE / surrogate physics: Python only proposes `ConversionLaw`
parameters, builds valid `battery-sim.experiment` v2 JSON contracts, compiles
them with `battery_sim_compile_experiment`, and executes them on the real GPU
via `battery_sim_chemistry_calibration_probe` (same `Simulation` / `CudaSolver`
as the viewer and native tests).

Protected contracts (`examples/contracts/module-4x4.json`,
`examples/contracts/fsri30-selfheat-selected-059.json`) are never modified.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
COMPILE_BIN = ROOT / "build/dev/battery_sim_compile_experiment"
PROBE_BIN = ROOT / "build/dev/battery_sim_chemistry_calibration_probe"
DEMO_PATH = ROOT / "examples/contracts/laboratory-demo.json"
HG2_PRESET_PATH = ROOT / "examples/contracts/batteries/lg-inr18650hg2.json"
V3_PATH = ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json"
V4_PATH = ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v4.json"
CHEM_OUT = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
OUT_DIR = ROOT / "data/calibration/hg2-runaway-cuda-20261123-r1"
REG_REPORT = ROOT / "data/model-registry/reports/hg2-runaway-cuda-20261123-r1.json"

R_GAS = 8.31446261815324


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hg2_experiment(
    demo: dict,
    hg2_model: dict,
    *,
    t_start_c: float,
    duration_s: float,
    max_dt_s: float,
    output_interval_s: float = 1.0,
    heater: bool = False,
) -> dict:
    """Build a valid battery-sim.experiment v2 contract matching battery_catalog_presets.cpp."""
    T0 = 273.15 + t_start_c
    r_in, h_in = [float(x) for x in hg2_model["geometry"]["dimensions_m"]]
    v_contents = math.pi * r_in * r_in * h_in
    conv = hg2_model["contents"]["conversion"]
    m_react = float(conv["mass_kg"])
    m_vol = float(conv["volatile_phase"]["initial_mass_kg"])
    v_pore = v_contents - m_react / 2300.0 - m_vol / 1200.0
    side = v_contents ** (1.0 / 3.0)

    e = copy.deepcopy(demo)
    e["id"] = "hg2-ftrc-cuda" if heater else "hg2-arc-cuda"
    e["battery_models"] = [copy.deepcopy(hg2_model)]
    e["assembly"]["batteries"][0]["model_id"] = hg2_model["id"]
    e["assembly"]["batteries"][0]["model_revision"] = hg2_model["revision"]
    e["assembly"]["batteries"][0]["initial_state"].update(
        {
            "temperature_k": T0,
            "shell_temperature_k": T0,
            "charged_fraction": 1.0,
            "precursor_fraction": 0.0,
            "aging_fraction": 0.0,
            "damage_fraction": 0.0,
        }
    )
    e["assembly"]["ports"] = []
    e["assembly"]["interfaces"] = []
    e["assembly"]["passive_cells"] = []
    e["assembly"]["electrical_circuit"] = {"mode": "unmapped_drives", "nodes": [], "branches": []}
    e["conditions"]["source_drives"] = []
    e["conditions"]["boundaries"] = []
    e["conditions"]["heating_protocols"] = []
    e["assembly"]["gas_network"]["network_integrator"] = "averaged"
    e["assembly"]["gas_network"]["coupled_gas_films"] = True
    e["assembly"]["gas_network"]["vapor_fuel_heat_j_kg"] = float(conv["volatile_phase"]["chemical_j_per_kg"])
    e["assembly"]["gas_network"]["reference_temperature_k"] = 298.15
    e["assembly"]["gas_network"]["compartments"] = [
        {
            "id": "inside-B",
            "contents_id": "B",
            "local_equilibrium": {
                "cell_id": "B",
                "thermal_volume": 0,
                "reactant_density_kg_m3": 2300.0,
                "residue_density_kg_m3": 2000.0,
            },
            "volume_m3": v_pore,
            "initial_mass_kg": 101325.0 * v_pore / (287.0 * T0),
            "initial_temperature_k": T0,
            "initial_oxidizer_mass_fraction": 0.0,
        },
        {
            "id": "cavity",
            "volume_m3": 0.5,
            "initial_mass_kg": 101325.0 * 0.5 / (287.0 * 298.15),
            "initial_temperature_k": 298.15,
            "initial_oxidizer_mass_fraction": 0.0,
        },
    ]
    e["numerics"]["batteries"]["B"] = {
        "divisions": [1, 1, 1],
        "internal_heat_transfer": "finite_volume",
        "geometry_approximation": {
            "geometry": {"kind": "prismatic", "dimensions_m": [side, side, side]},
            "reason": "Equal-volume 1x1x1 single-cell CUDA runaway contract",
        },
    }
    e["numerics"]["simulation"] = {
        "duration_s": float(duration_s),
        "max_dt_s": float(max_dt_s),
        "minimum_dt_s": 0.005,
        "output_interval_s": float(output_interval_s),
        "stability_factor": 0.4,
    }
    if heater:
        # Match battery_catalog_presets.cpp add_external_heater(wrap, 940 W, 2000 s, 15 J/K, 900 K cutoff)
        h_id = "H_wrap"
        h_cap = 15.0
        wall = float(hg2_model["shell"]["thickness_m"])
        outer = side + 2.0 * wall
        face_area = outer * outer
        e["assembly"]["passive_cells"].append(
            {
                "id": h_id,
                "material_id": "heater-wrap",
                "geometry": {"kind": "prismatic", "dimensions_m": [outer, outer, 0.002]},
                "pose": {"position_m": [0.0, 0.0, outer], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
                "thermal": {
                    "heat_capacity_j_per_k": h_cap,
                    "conductivity_w_per_m_k": [15.0, 15.0, 15.0],
                    "initial_temperature_k": T0,
                },
            }
        )
        e["assembly"]["ports"].append(
            {
                "id": f"{h_id}:contact",
                "cell_id": h_id,
                "frame": "local",
                "area_m2": 4.0 * face_area,
                "centroid_m": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, -1.0],
            }
        )
        for face in ("+x", "-x", "+y", "-y"):
            e["assembly"]["interfaces"].append(
                {
                    "id": f"{h_id}:to:{face}",
                    "port_a": f"{h_id}:contact",
                    "port_b": f"B:case:{face}:outer",
                    "connectivity": {
                        "kind": "constant",
                        "conductance_w_per_k": 1000.0 * face_area,
                    },
                }
            )
        e["conditions"]["heating_protocols"].append(
            {
                "id": f"{h_id}:protocol",
                "cell_id": h_id,
                "power_w": 940.0,
                "start_s": 0.0,
                "end_s": 2000.0,
                "sensor_cell_id": "B",
                "cutoff_temperature_k": 900.0,
                "latch_cutoff": True,
            }
        )
    return e


def run_cuda_experiment(exp: dict, duration_s: float) -> list[dict]:
    """Compile experiment-v2 and execute on real CUDA via native binaries."""
    with tempfile.TemporaryDirectory(prefix="hg2_cuda_") as tmp:
        ep = Path(tmp) / "exp.json"
        sp = Path(tmp) / "scen.json"
        ep.write_text(json.dumps(exp))
        c = subprocess.run([str(COMPILE_BIN), str(ep)], capture_output=True, text=True)
        if c.returncode != 0:
            raise RuntimeError(f"compile_experiment failed: {c.stderr}")
        sp.write_text(c.stdout)
        p = subprocess.run([str(PROBE_BIN), str(sp), str(duration_s)], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"chemistry_calibration_probe failed: {p.stderr}")
        rows = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    return [r for r in rows if "batteries" in r]


def eval_arc_cuda(demo: dict, hg2_model: dict, *, max_dt_s: float = 0.25) -> dict:
    exp = build_hg2_experiment(
        demo,
        hg2_model,
        t_start_c=160.0,
        duration_s=1200.0,
        max_dt_s=max_dt_s,
        output_interval_s=1.0,
        heater=False,
    )
    t0 = time.monotonic()
    samples = run_cuda_experiment(exp, 1200.0)
    wall_s = time.monotonic() - t0
    ts = np.array([r["time_s"] for r in samples], dtype=float)
    tc = np.array([r["batteries"]["B"]["c"] for r in samples], dtype=float)
    chem0 = float(samples[0]["batteries"]["B"]["chemical_remaining_j"])
    chem = np.array([r["batteries"]["B"]["chemical_remaining_j"] for r in samples], dtype=float)

    t_vent = next((r["batteries"]["B"]["c"] for r in samples if r.get("all_open_channel_area_m2", 0.0) > 1e-12), None)
    t48 = t48_s = None
    for i in range(1, len(samples)):
        dt = ts[i] - ts[i - 1]
        if dt > 0.0:
            rate = (tc[i] - tc[i - 1]) / dt * 60.0
            if rate >= 48.0:
                t48 = float(tc[i])
                t48_s = float(ts[i])
                break
    stage4_s = None
    if t48_s is not None:
        done = np.flatnonzero((ts >= t48_s) & (chem < 0.05 * chem0))
        if done.size:
            stage4_s = float(ts[int(done[0])] - t48_s)

    conv = hg2_model["contents"]["conversion"]
    r1_25 = float(conv["degradation_rate_per_s"]) * math.exp(
        float(conv["degradation_activation_j_per_mol"]) / R_GAS * (1.0 / float(conv["degradation_reference_k"]) - 1.0 / 298.15)
    )
    cal_1yr_pct = 100.0 * (1.0 - math.exp(-r1_25 * 365.25 * 86400.0))

    last_b = samples[-1]["batteries"]["B"]
    evap_kg = float(last_b["evaporated_kg"] - last_b["condensed_kg"])
    r2_gas_kg = float(last_b["R2_generated_gas_kg"])
    r2_solid_kj = float(last_b["R2_j"]) / 1000.0
    net_incell_kj = r2_solid_kj - evap_kg * 500.0
    gas_chem_kj = (
        float(conv["gas_chemical_fraction"]) * float(last_b["R2_j"]) / max(1e-9, 1.0 - float(conv["gas_chemical_fraction"]))
        + evap_kg * float(conv["volatile_phase"]["chemical_j_per_kg"])
    ) / 1000.0

    return {
        "wall_s": round(wall_s, 3),
        "T_vent_c": t_vent,
        "T_at_48c_min": t48,
        "stage4_s": stage4_s,
        "T_max_c": float(np.max(tc)),
        "cal_1yr_pct": cal_1yr_pct,
        "net_incell_kj": net_incell_kj,
        "net_total_kj": net_incell_kj + gas_chem_kj,
        "total_gas_vapor_g": (evap_kg + r2_gas_kg) * 1000.0,
        "max_thermal_residual_j": float(max(abs(r["thermal_residual_j"]) for r in samples)),
        "max_chemical_residual_j": float(max(abs(r["chemical_residual_j"]) for r in samples)),
        "max_mass_residual_kg": float(max(abs(r["mass_residual_kg"]) for r in samples)),
    }


def apply_params(base_model: dict, x: np.ndarray) -> dict:
    """x = [log_k1, ea1_kj, log_tau1, log_k2, ea2_kj, f_gas, b_gas]."""
    m = copy.deepcopy(base_model)
    c = m["contents"]["conversion"]
    c["degradation_rate_per_s"] = float(math.exp(x[0]))
    c["degradation_activation_j_per_mol"] = float(x[1] * 1000.0)
    c["degradation_access_time_s"] = float(math.exp(x[2]))
    c["reaction_rate_per_s"] = float(math.exp(x[3]))
    c["reaction_activation_j_per_mol"] = float(x[4] * 1000.0)
    c["gas_chemical_fraction"] = float(x[5])
    c["gas_yield_temperature_per_k"] = float(x[6])
    return m


def params_from_conv(c: dict) -> np.ndarray:
    return np.array(
        [
            math.log(float(c["degradation_rate_per_s"])),
            float(c["degradation_activation_j_per_mol"]) / 1000.0,
            math.log(float(c["degradation_access_time_s"])),
            math.log(float(c["reaction_rate_per_s"])),
            float(c["reaction_activation_j_per_mol"]) / 1000.0,
            float(c["gas_chemical_fraction"]),
            float(c["gas_yield_temperature_per_k"]),
        ],
        dtype=float,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true", help="Evaluate v3 and current v6 seeds on CUDA without fitting")
    ap.add_argument("--max-nfev", type=int, default=45)
    ap.add_argument("--write", action="store_true", help="Write calibrated chemistry to runaway-chemistry-v1 and unified-lifecycle-v4")
    args = ap.parse_args()

    demo = json.loads(DEMO_PATH.read_text())
    hg2_base = json.loads(HG2_PRESET_PATH.read_text())
    v3 = json.loads(V3_PATH.read_text())
    v6_chem = json.loads(CHEM_OUT.read_text())

    # Evaluate both seeds on real CUDA
    m_v3 = copy.deepcopy(hg2_base)
    m_v3["contents"]["conversion"] = copy.deepcopy(v3["conversion"])
    res_v3 = eval_arc_cuda(demo, m_v3, max_dt_s=0.1)
    print("CUDA seed v3:", json.dumps(res_v3, indent=2))

    res_v6 = eval_arc_cuda(demo, hg2_base, max_dt_s=0.1)
    print("CUDA current v6:", json.dumps(res_v6, indent=2))

    if args.check_only:
        return

    # Fit directly on real CUDA starting from v3 (compatible CUDA-passing seed)
    x0 = params_from_conv(v3["conversion"])
    lo = np.array([math.log(1e-7), 90.0, math.log(0.1), math.log(1e-3), 100.0, 0.36, 0.04])
    hi = np.array([math.log(1e-4), 150.0, math.log(10.0), math.log(0.5), 185.0, 0.46, 0.20])

    eval_count = [0]

    def residuals(x: np.ndarray) -> np.ndarray:
        eval_count[0] += 1
        m = apply_params(m_v3, x)
        r = eval_arc_cuda(demo, m, max_dt_s=0.25)
        tv = r["T_vent_c"] if r["T_vent_c"] is not None else 300.0
        t48 = r["T_at_48c_min"] if r["T_at_48c_min"] is not None else 350.0
        s4 = r["stage4_s"] if r["stage4_s"] is not None else 200.0
        res = np.array(
            [
                (tv - 165.0) / 2.0,
                (t48 - 190.0) / 2.5,
                (s4 - 28.5) / 2.0,
                (r["T_max_c"] - 615.0) / 10.0,
                (r["net_incell_kj"] - 28.2) / 0.5,
                (r["net_total_kj"] - 64.44) / 0.8,
                max(0.0, r["cal_1yr_pct"] - 1.5) * 4.0,
            ],
            dtype=float,
        )
        print(
            f"[{eval_count[0]:02d}] T_vent={tv:.2f} T@48={t48:.2f} s4={s4:.2f} "
            f"Tmax={r['T_max_c']:.2f} incell={r['net_incell_kj']:.2f} tot={r['net_total_kj']:.2f} "
            f"cal={r['cal_1yr_pct']:.2f}% ({r['wall_s']}s)"
        )
        return res

    opt = least_squares(residuals, x0, bounds=(lo, hi), diff_step=2e-2, max_nfev=args.max_nfev)
    m_best = apply_params(m_v3, opt.x)
    # High-resolution CUDA verification at max_dt_s = 0.10 (matching battery_catalog_presets.cpp)
    final_cuda = eval_arc_cuda(demo, m_best, max_dt_s=0.10)
    print("\nFINAL CUDA VERIFICATION (max_dt=0.10 s):")
    print(json.dumps(final_cuda, indent=2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "campaign": "hg2-runaway-cuda-20261123-r1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": "native CUDA (battery_sim_compile_experiment + battery_sim_chemistry_calibration_probe)",
        "seed": str(V3_PATH.relative_to(ROOT)),
        "seed_cuda": res_v3,
        "prior_python_v6_cuda": res_v6,
        "fitted_conversion": m_best["contents"]["conversion"],
        "final_cuda_verification": final_cuda,
        "optimizer": {"nfev": int(opt.nfev), "cost": float(opt.cost), "success": bool(opt.success)},
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    REG_REPORT.write_text(json.dumps(report, indent=2) + "\n")

    if args.write:
        chem = copy.deepcopy(v6_chem)
        chem["conversion"] = copy.deepcopy(m_best["contents"]["conversion"])
        chem["cuda_calibration_report"] = str(REG_REPORT.relative_to(ROOT))
        chem["cuda_arc_160c_verification"] = final_cuda
        CHEM_OUT.write_text(json.dumps(chem, indent=2) + "\n")

        v4 = json.loads(V4_PATH.read_text())
        v4["conversion"] = copy.deepcopy(m_best["contents"]["conversion"])
        v4["cuda_arc_160c_verification"] = final_cuda
        V4_PATH.write_text(json.dumps(v4, indent=2) + "\n")
        print(f"Updated {CHEM_OUT} and {V4_PATH}")


if __name__ == "__main__":
    main()
