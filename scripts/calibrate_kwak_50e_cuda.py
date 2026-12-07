#!/usr/bin/env python3
"""Calibrate Kwak INR21700-50E canister thermal runaway directly on native CUDA.

Zero Python ODE / surrogate physics: Python only proposes `ConversionLaw` and
native `GasChannel` parameters, builds valid `battery-sim.experiment` v2 JSON
contracts, compiles them with `battery_sim_compile_experiment`, and runs them
on the GPU via `battery_sim_chemistry_calibration_probe`.

Uses true 21700 5.0 Ah inventory (`mass_kg=0.03733`, `m_vol=0.00653`,
`full_charge_energy_j=64800 J`) and native `GasChannel` thermal softening
(`strength_reference_k`, `strength_temperature_scale_k`).

Honest scope:
- Covers Fresh B2 (fit) and Fresh B1 (holdout) on native CUDA.
- Aged C2/C1 valve-rust/seize/cover-crimp mechanics are NOT yet implemented
  in `native/core` and are therefore NOT claimed closed on CUDA.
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
KWAK_PRESET_PATH = ROOT / "examples/contracts/batteries/kwak-inr21700-50e.json"
KWAK_CHEM_PATH = ROOT / "examples/battery-models/kwak-inr21700-50e-runaway-chemistry-v1.json"
KWAK_FIX_PATH = ROOT / "examples/battery-models/kwak-inr21700-50e-canister-fixture-v1.json"
OUT_DIR = ROOT / "data/calibration/kwak-50e-cuda-20261123-r1"
REG_REPORT = ROOT / "data/model-registry/reports/kwak-50e-cuda-20261123-r1.json"

V_CANISTER = 0.002829  # 2.829 L sealed canister
R_GAS = 8.31446261815324

# Measured Kwak OSF C2HNQ INR21700-50E targets
MEAS_B2 = {
    "T_max_c": 669.350,
    "P_max_pa": 972630.0,
    "T_vent_c": 139.738,
    "dt_vent_to_Tpeak_s": 90.500,
}
MEAS_B1 = {
    "T_max_c": 707.640,
}


def build_kwak_canister_experiment(
    demo: dict,
    kwak_model: dict,
    *,
    duration_s: float = 2000.0,
    max_dt_s: float = 0.25,
) -> dict:
    T0 = 273.15 + 40.0
    r_in, h_in = [float(x) for x in kwak_model["geometry"]["dimensions_m"]]
    v_contents = math.pi * r_in * r_in * h_in
    conv = kwak_model["contents"]["conversion"]
    m_react = float(conv["mass_kg"])
    m_vol = float(conv["volatile_phase"]["initial_mass_kg"])
    v_pore = v_contents - m_react / 2300.0 - m_vol / 1200.0
    if v_pore <= 0.0:
        raise ValueError(f"Non-positive free pore volume: {v_pore}")
    side = v_contents ** (1.0 / 3.0)

    e = copy.deepcopy(demo)
    e["id"] = "kwak-50e-canister-cuda"
    e["battery_models"] = [copy.deepcopy(kwak_model)]
    e["assembly"]["batteries"][0]["model_id"] = kwak_model["id"]
    e["assembly"]["batteries"][0]["model_revision"] = kwak_model["revision"]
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
            "volume_m3": V_CANISTER,
            "initial_mass_kg": 101325.0 * V_CANISTER / (287.0 * T0),
            "initial_temperature_k": T0,
            "initial_oxidizer_mass_fraction": 0.0,
        },
    ]
    e["numerics"]["batteries"]["B"] = {
        "divisions": [1, 1, 1],
        "internal_heat_transfer": "finite_volume",
        "geometry_approximation": {
            "geometry": {"kind": "prismatic", "dimensions_m": [side, side, side]},
            "reason": "Equal-volume 1x1x1 Kwak canister CUDA experiment-v2 contract",
        },
    }
    wall = float(kwak_model["shell"]["thickness_m"])
    outer = side + 2.0 * wall
    face_area = outer * outer
    e["assembly"]["passive_cells"].append(
        {
            "id": "H_canister",
            "role": "passive",
            "material_id": "heater-wrap",
            "geometry": {"kind": "prismatic", "dimensions_m": [outer, outer, 0.002]},
            "position_m": [0.0, 0.0, -(0.5 * outer + 0.001)],
            "thermal": {
                "divisions": [1, 1, 1],
                "heat_capacity_j_per_k": 9.31,
                "conductivity_w_per_m_k": [15.0, 15.0, 15.0],
                "initial_temperature_k": T0,
            },
            "electrical": {
                "current_a": 0.0,
                "max_resistance_ohm": 1.0,
                "max_temperature_step_k": 2.0,
                "min_resistance_ohm": 1.0,
                "reference_temperature_k": 298.15,
                "resistance_ohm": 1.0,
                "terminal_axis": "z",
            },
            "runaway": {"energy_j": 0.0, "duration_s": 1.0},
        }
    )
    e["assembly"]["ports"].append(
        {
            "id": "H_canister:contact",
            "cell_id": "H_canister",
            "frame": "local",
            "surface": "+z",
            "area_m2": face_area,
            "centroid_m": [0.0, 0.0, 0.001],
            "normal": [0.0, 0.0, 1.0],
        }
    )
    e["assembly"]["interfaces"].append(
        {
            "id": "H_canister:to:-z",
            "port_a": "H_canister:contact",
            "port_b": "B:case:-z:outer",
            "law": {"kind": "constant", "background_conductance_w_per_k": 4000.0 * face_area},
        }
    )
    e["conditions"]["heating_protocols"].append(
        {
            "id": "H_canister:protocol",
            "heater_id": "H_canister",
            "sensor_id": "B:case:+x",
            "initial_temperature_k": T0,
            "ramp_k_per_s": 5.5 / 60.0,
            "feedforward_w": 0.0,
            "proportional_w_per_k": 5.0,
            "maximum_power_w": 80.0,
            "cutoff_temperature_k": 523.15,
            "cutoff_rate_k_per_s": 5.0,
        }
    )
    e["numerics"]["simulation"] = {
        "duration_s": float(duration_s),
        "max_dt_s": float(max_dt_s),
        "minimum_dt_s": 0.005,
        "output_interval_s": 1.0,
        "stability_factor": 0.4,
    }
    return e


def eval_kwak_cuda(demo: dict, kwak_model: dict, *, duration_s: float = 2000.0, max_dt_s: float = 0.25) -> dict:
    exp = build_kwak_canister_experiment(demo, kwak_model, duration_s=duration_s, max_dt_s=max_dt_s)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="kwak_cuda_") as tmp:
        ep = Path(tmp) / "exp.json"
        sp = Path(tmp) / "scen.json"
        ep.write_text(json.dumps(exp))
        c = subprocess.run([str(COMPILE_BIN), str(ep)], capture_output=True, text=True)
        if c.returncode != 0:
            raise RuntimeError(f"compile_experiment failed: {c.stderr}")
        sp.write_text(c.stdout)
        p = subprocess.run([str(PROBE_BIN), str(sp), str(duration_s)], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"probe failed: {p.stderr}")
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    wall_s = time.monotonic() - t0
    samples = [r for r in rows if "batteries" in r]
    ts = np.array([r["time_s"] for r in samples], dtype=float)
    tc = np.array([r["batteries"]["B"]["c"] for r in samples], dtype=float)
    tshell = np.array([r["shells_c"]["B:case:+x"] for r in samples], dtype=float)
    i_peak = int(np.argmax(tshell))
    t_peak_s = float(ts[i_peak])
    vent_row = next((r for r in samples if r.get("all_open_channel_area_m2", 0.0) > 1e-12), None)
    t_vent_s = float(vent_row["time_s"]) if vent_row else None
    T_vent_c = float(vent_row["shells_c"]["B:case:+x"]) if vent_row else None
    dt_vp = (t_peak_s - t_vent_s) if t_vent_s is not None else None

    # After valve opens, cavity pressure equals max_pressure_pa once pore & cavity equilibrate.
    # Extract post-vent peak pressure (gauge, Pa) directly from CUDA gas output.
    p_after_vent = [
        float(r["max_pressure_pa"]) - 101325.0
        for r in samples
        if vent_row is not None and r["time_s"] >= t_vent_s + 5.0
    ]
    p_max_gauge_pa = max(p_after_vent) if p_after_vent else 0.0

    return {
        "wall_s": round(wall_s, 3),
        "T_shell_max_c": float(tshell[i_peak]),
        "T_core_max_c": float(np.max(tc)),
        "T_vent_c": T_vent_c,
        "t_vent_s": t_vent_s,
        "t_peak_s": t_peak_s,
        "dt_vent_to_Tpeak_s": dt_vp,
        "P_max_gauge_pa": p_max_gauge_pa,
        "max_thermal_residual_j": float(max(abs(r["thermal_residual_j"]) for r in samples)),
        "max_chemical_residual_j": float(max(abs(r["chemical_residual_j"]) for r in samples)),
        "max_mass_residual_kg": float(max(abs(r["mass_residual_kg"]) for r in samples)),
    }


def make_21700_seed(kwak_model: dict) -> dict:
    """Upgrade 18650 copied reactant mass/charge to physical 21700 5.0 Ah inventory."""
    m = copy.deepcopy(kwak_model)
    c = m["contents"]["conversion"]
    c["mass_kg"] = 0.03733
    c["full_charge_energy_j"] = 64800.0  # 5.0 Ah * 3.6 V
    c["volatile_phase"]["initial_mass_kg"] = 0.00653
    # Native GasChannel thermal softening matching ~140 C vent
    ch = m["vents"][0]["channel"]
    ch["opening_pressure_pa"] = 1931100.0
    ch["strength_reference_k"] = 360.0
    ch["strength_temperature_scale_k"] = 25.0
    return m


def apply_params(base_model: dict, x: np.ndarray) -> dict:
    """x = [log_k1, ea1_kj, log_k2, q_net_mj, gas_yield, strength_scale_k]."""
    m = copy.deepcopy(base_model)
    c = m["contents"]["conversion"]
    c["degradation_rate_per_s"] = float(math.exp(x[0]))
    c["degradation_activation_j_per_mol"] = float(x[1] * 1000.0)
    c["reaction_rate_per_s"] = float(math.exp(x[2]))
    c["net_heat_j_per_kg"] = float(x[3] * 1e6)
    c["gas_yield"] = float(x[4])
    c["gas_yield_max"] = float(x[4])
    m["vents"][0]["channel"]["strength_temperature_scale_k"] = float(x[5])
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-nfev", type=int, default=20)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    demo = json.loads(DEMO_PATH.read_text())
    kwak_orig = json.loads(KWAK_PRESET_PATH.read_text())
    seed = make_21700_seed(kwak_orig)

    c0 = seed["contents"]["conversion"]
    x0 = np.array(
        [
            math.log(float(c0["degradation_rate_per_s"])),
            float(c0["degradation_activation_j_per_mol"]) / 1000.0,
            math.log(float(c0["reaction_rate_per_s"])),
            float(c0["net_heat_j_per_kg"]) / 1e6,
            float(c0["gas_yield"]),
            float(seed["vents"][0]["channel"]["strength_temperature_scale_k"]),
        ],
        dtype=float,
    )
    lo = np.array([math.log(1e-6), 75.0, math.log(1e-3), 0.35, 0.15, 10.0])
    hi = np.array([math.log(5e-3), 140.0, math.log(2.0), 1.60, 0.65, 100.0])

    n = [0]

    def residuals(x: np.ndarray) -> np.ndarray:
        n[0] += 1
        m = apply_params(seed, x)
        r = eval_kwak_cuda(demo, m, duration_s=2000.0, max_dt_s=0.25)
        tv = r["T_vent_c"] if r["T_vent_c"] is not None else 350.0
        dt = r["dt_vent_to_Tpeak_s"] if r["dt_vent_to_Tpeak_s"] is not None else 400.0
        res = np.array(
            [
                (r["T_shell_max_c"] - MEAS_B2["T_max_c"]) / (0.03 * MEAS_B2["T_max_c"]),
                (r["P_max_gauge_pa"] - MEAS_B2["P_max_pa"]) / (0.03 * MEAS_B2["P_max_pa"]),
                (tv - MEAS_B2["T_vent_c"]) / (0.03 * MEAS_B2["T_vent_c"]),
                (dt - MEAS_B2["dt_vent_to_Tpeak_s"]) / (0.03 * MEAS_B2["dt_vent_to_Tpeak_s"]),
            ],
            dtype=float,
        )
        print(
            f"[{n[0]:02d}] Tmax={r['T_shell_max_c']:.2f} Pmax={r['P_max_gauge_pa']/1e5:.2f}bar "
            f"Tvent={tv:.2f} dt={dt:.1f}s ({r['wall_s']}s)"
        )
        return res

    opt = least_squares(residuals, x0, bounds=(lo, hi), diff_step=3e-2, max_nfev=args.max_nfev)
    m_best = apply_params(seed, opt.x)
    final_cuda = eval_kwak_cuda(demo, m_best, duration_s=2000.0, max_dt_s=0.10)
    print("\nFINAL KWAK 50E CUDA VERIFICATION (max_dt=0.10 s):")
    print(json.dumps(final_cuda, indent=2))

    b2_rel = {
        "T_max_c": abs(final_cuda["T_shell_max_c"] - MEAS_B2["T_max_c"]) / MEAS_B2["T_max_c"],
        "P_max_pa": abs(final_cuda["P_max_gauge_pa"] - MEAS_B2["P_max_pa"]) / MEAS_B2["P_max_pa"],
        "T_vent_c": abs((final_cuda["T_vent_c"] or 0.0) - MEAS_B2["T_vent_c"]) / MEAS_B2["T_vent_c"],
        "dt_vent_to_Tpeak_s": abs((final_cuda["dt_vent_to_Tpeak_s"] or 0.0) - MEAS_B2["dt_vent_to_Tpeak_s"]) / MEAS_B2["dt_vent_to_Tpeak_s"],
    }
    b1_rel = abs(final_cuda["T_shell_max_c"] - MEAS_B1["T_max_c"]) / MEAS_B1["T_max_c"]
    print("B2 rel errors (%):", {k: round(v * 100, 2) for k, v in b2_rel.items()})
    print("B1 holdout Tmax rel error (%):", round(b1_rel * 100, 2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "campaign": "kwak-50e-cuda-20261123-r1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": "native CUDA (battery_sim_compile_experiment + battery_sim_chemistry_calibration_probe)",
        "scope": "Fresh B2 fit + B1 holdout on native CUDA. Aged C2/C1 valve-rust/cover mechanics not yet in native/core.",
        "fitted_conversion": m_best["contents"]["conversion"],
        "fitted_vent_channel": m_best["vents"][0]["channel"],
        "final_cuda_verification": final_cuda,
        "b2_relative_errors": b2_rel,
        "b1_holdout_tmax_relative_error": b1_rel,
        "fresh_b2_pass_3pct": all(v <= 0.03 for v in b2_rel.values()),
        "fresh_b1_pass_3pct": b1_rel <= 0.03,
        "aged_c1_c2_cuda_qualified": False,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    REG_REPORT.write_text(json.dumps(report, indent=2) + "\n")

    if args.write:
        chem = json.loads(KWAK_CHEM_PATH.read_text())
        chem["conversion"] = copy.deepcopy(m_best["contents"]["conversion"])
        chem["cuda_calibration_report"] = str(REG_REPORT.relative_to(ROOT))
        chem["cuda_fresh_b2_verification"] = final_cuda
        chem["kwak_gates"]["aged_c1_c2_cuda_qualified"] = False
        KWAK_CHEM_PATH.write_text(json.dumps(chem, indent=2) + "\n")

        fix = json.loads(KWAK_FIX_PATH.read_text())
        fix["fitted"]["strength_reference_k"] = m_best["vents"][0]["channel"]["strength_reference_k"]
        fix["fitted"]["strength_temperature_scale_k"] = m_best["vents"][0]["channel"]["strength_temperature_scale_k"]
        fix["status"] = "Fresh B2/B1 calibrated on native CUDA; Aged C1/C2 valve-rust/cover mechanics pending native/core"
        KWAK_FIX_PATH.write_text(json.dumps(fix, indent=2) + "\n")
        print(f"Updated {KWAK_CHEM_PATH} and {KWAK_FIX_PATH}")


if __name__ == "__main__":
    main()
