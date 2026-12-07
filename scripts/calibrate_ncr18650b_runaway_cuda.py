#!/usr/bin/env python3
"""Calibrate Panasonic NCR18650B single-cell runaway chemistry directly on native CUDA.

Zero Python ODE / surrogate physics: Python only proposes `ConversionLaw` and
`GasChannel` parameters, compiles a valid `battery-sim.experiment` v2 contract
with `battery_sim_compile_experiment`, and executes it on the GPU via
`battery_sim_chemistry_calibration_probe`.

Physical invariants:
- Keeps `panasonic-ncr18650b` 3D-CUDA-calibrated electro-thermal properties
  (`heat_capacity_j_per_k = 59.0787 J/K`, `conductivity`, `shell`, `electrical`)
  100% FROZEN so 1-RC + Peltier + R(SOC)/R(T) (`0.79 K` RMSE) is preserved.
- Targets:
  - UL FSRI Table 2 (6 C/min cell-level): T_vent = 130 C, T_runaway = 204 C,
    gas+vapor ~ 7.5-8.5 g (~7.1 L/cell).
  - NREL BFD v2 `Panasonic 18650-BE` (3.2 Ah, 3.6 V, NCA):
    Fit Run050 Corrected-Total-Energy = 62.36 kJ (Holdout Run051 = 58.41 kJ),
    fast NCA burst (~3-8 s), adiabatic/shell peak ~750-800 C.
  - Room-temperature calendar fade < 1.5%/yr.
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
NCR_PRESET_PATH = ROOT / "examples/contracts/batteries/panasonic-ncr18650b.json"
CHEM_OUT = ROOT / "examples/battery-models/panasonic-ncr18650b-runaway-chemistry-v1.json"
OUT_DIR = ROOT / "data/calibration/ncr18650b-runaway-cuda-20261123-r1"
REG_REPORT = ROOT / "data/model-registry/reports/ncr18650b-runaway-cuda-20261123-r1.json"

R_GAS = 8.31446261815324

TARGETS = {
    "T_vent_c": 130.0,
    "T_runaway_c": 204.0,
    "net_incell_kj_run050_fit": 62.3564758640447,
    "net_incell_kj_run051_holdout": 58.405236661342165,
    "gas_chem_kj_air_r3": 48.0,
    "burst_10_90_s": 5.0,
    "total_gas_vapor_g": 8.0,
}


def build_ncr_ul9540a_experiment(
    demo: dict,
    ncr_model: dict,
    *,
    duration_s: float = 2400.0,
    max_dt_s: float = 0.25,
) -> dict:
    """Single-cell 6 C/min (0.1 K/s) UL 9540A ramp contract on native CUDA."""
    T0 = 298.15
    r_in, h_in = [float(x) for x in ncr_model["geometry"]["dimensions_m"]]
    v_contents = math.pi * r_in * r_in * h_in
    conv = ncr_model["contents"]["conversion"]
    m_react = float(conv["mass_kg"])
    m_vol = float(conv["volatile_phase"]["initial_mass_kg"])
    v_pore = v_contents - m_react / 2300.0 - m_vol / 1200.0
    if v_pore <= 0.0:
        raise ValueError(f"Non-positive free pore volume: {v_pore}")
    side = v_contents ** (1.0 / 3.0)

    e = copy.deepcopy(demo)
    e["id"] = "ncr18650b-single-cell-ul9540a-cuda"
    e["battery_models"] = [copy.deepcopy(ncr_model)]
    e["assembly"]["batteries"][0]["model_id"] = ncr_model["id"]
    e["assembly"]["batteries"][0]["model_revision"] = ncr_model["revision"]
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
            "initial_mass_kg": 101325.0 * 0.5 / (287.0 * T0),
            "initial_temperature_k": T0,
            "initial_oxidizer_mass_fraction": 0.0,
        },
    ]
    e["numerics"]["batteries"]["B"] = {
        "divisions": [1, 1, 1],
        "internal_heat_transfer": "finite_volume",
        "geometry_approximation": {
            "geometry": {"kind": "prismatic", "dimensions_m": [side, side, side]},
            "reason": "Equal-volume 1x1x1 single-cell NCR18650B UL 9540A CUDA contract",
        },
    }
    wall = float(ncr_model["shell"]["thickness_m"])
    outer = side + 2.0 * wall
    face_area = outer * outer
    e["assembly"]["passive_cells"].append(
        {
            "id": "H_ul9540a",
            "role": "passive",
            "material_id": "heater-film",
            "geometry": {"kind": "prismatic", "dimensions_m": [outer, outer, 0.002]},
            "position_m": [0.0, 0.0, -(0.5 * outer + 0.001)],
            "thermal": {
                "divisions": [1, 1, 1],
                "heat_capacity_j_per_k": 3.0,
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
            "id": "H_ul9540a:contact",
            "cell_id": "H_ul9540a",
            "frame": "local",
            "surface": "+z",
            "area_m2": face_area,
            "centroid_m": [0.0, 0.0, 0.001],
            "normal": [0.0, 0.0, 1.0],
        }
    )
    e["assembly"]["interfaces"].append(
        {
            "id": "H_ul9540a:to:-z",
            "port_a": "H_ul9540a:contact",
            "port_b": "B:case:-z:outer",
            "law": {"kind": "constant", "background_conductance_w_per_k": 4000.0 * face_area},
        }
    )
    e["conditions"]["heating_protocols"].append(
        {
            "id": "H_ul9540a:protocol",
            "heater_id": "H_ul9540a",
            "sensor_id": "B:case:+x",
            "initial_temperature_k": T0,
            "ramp_k_per_s": 6.0 / 60.0,
            "feedforward_w": 0.0,
            "proportional_w_per_k": 4.0,
            "maximum_power_w": 80.0,
            "cutoff_temperature_k": 573.15,
            "cutoff_rate_k_per_s": 1.0,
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


def eval_ncr_cuda(demo: dict, ncr_model: dict, *, duration_s: float = 2400.0, max_dt_s: float = 0.25) -> dict:
    exp = build_ncr_ul9540a_experiment(demo, ncr_model, duration_s=duration_s, max_dt_s=max_dt_s)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ncr_cuda_") as tmp:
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

    vent_row = next((r for r in samples if r.get("all_open_channel_area_m2", 0.0) > 1e-12), None)
    t_vent_c = float(vent_row["shells_c"]["B:case:+x"]) if vent_row else None

    # Thermal runaway onset: shell dT/dt >= 1.0 K/s (60 C/min)
    t_runaway_c = None
    t_runaway_s = None
    for i in range(1, len(samples)):
        dt = ts[i] - ts[i - 1]
        if dt > 0.0 and (tshell[i] - tshell[i - 1]) / dt >= 1.0:
            t_runaway_c = float(tshell[i])
            t_runaway_s = float(ts[i])
            break

    i_peak = int(np.argmax(tshell))
    t_peak_c = float(tshell[i_peak])
    burst_10_90 = None
    if t_runaway_c is not None and t_peak_c > t_runaway_c + 100.0:
        lo_t = t_runaway_c + 0.1 * (t_peak_c - t_runaway_c)
        hi_t = t_runaway_c + 0.9 * (t_peak_c - t_runaway_c)
        i_lo = next((i for i in range(i_peak) if ts[i] >= t_runaway_s and tshell[i] >= lo_t), None)
        i_hi = next((i for i in range(i_peak + 1) if ts[i] >= t_runaway_s and tshell[i] >= hi_t), None)
        if i_lo is not None and i_hi is not None:
            burst_10_90 = float(ts[i_hi] - ts[i_lo])

    conv = ncr_model["contents"]["conversion"]
    r1_25 = float(conv["degradation_rate_per_s"]) * math.exp(
        float(conv["degradation_activation_j_per_mol"]) / R_GAS * (1.0 / float(conv["degradation_reference_k"]) - 1.0 / 298.15)
    )
    cal_1yr_pct = 100.0 * (1.0 - math.exp(-r1_25 * 365.25 * 86400.0))

    last_b = samples[-1]["batteries"]["B"]
    evap_kg = float(last_b["evaporated_kg"] - last_b["condensed_kg"])
    r2_gas_kg = float(last_b["R2_generated_gas_kg"])
    r2_solid_kj = float(last_b["R2_j"]) / 1000.0
    net_incell_kj = r2_solid_kj - evap_kg * 500.0
    fg = float(conv["gas_chemical_fraction"])
    gas_chem_kj = (
        fg * float(last_b["R2_j"]) / max(1e-9, 1.0 - fg)
        + evap_kg * float(conv["volatile_phase"]["chemical_j_per_kg"])
    ) / 1000.0

    return {
        "wall_s": round(wall_s, 3),
        "T_vent_c": t_vent_c,
        "T_runaway_c": t_runaway_c,
        "T_shell_max_c": t_peak_c,
        "T_core_max_c": float(np.max(tc)),
        "burst_10_90_s": burst_10_90,
        "cal_1yr_pct": cal_1yr_pct,
        "net_incell_kj": net_incell_kj,
        "gas_chem_kj": gas_chem_kj,
        "net_total_in_air_kj": net_incell_kj + gas_chem_kj,
        "total_gas_vapor_g": (evap_kg + r2_gas_kg) * 1000.0,
        "max_thermal_residual_j": float(max(abs(r["thermal_residual_j"]) for r in samples)),
        "max_chemical_residual_j": float(max(abs(r["chemical_residual_j"]) for r in samples)),
        "max_mass_residual_kg": float(max(abs(r["mass_residual_kg"]) for r in samples)),
    }


def make_seed(ncr_orig: dict) -> dict:
    """Build physical 18650 NCA 3.25 Ah seed preserving frozen electro-thermal properties."""
    m = copy.deepcopy(ncr_orig)
    c = m["contents"]["conversion"]
    c["mass_kg"] = 0.022
    c["reactant_cp"] = 900.0
    c["activated_cp"] = 900.0
    c["residue_cp"] = 800.0
    c["full_charge_energy_j"] = 43170.15747215521
    # Anoxic NREL S-FTRC Run050 = 62.36 kJ in-cell (R2_solid - 2.1 kJ latent).
    # With gas_chemical_fraction ~ 0.34, E_pool = 64.5 / 0.66 ~ 97.7 kJ => q_int ~ 2.48 MJ/kg.
    c["net_heat_j_per_kg"] = 2480000.0
    c["degradation_rate_per_s"] = 2.4e-5
    c["degradation_reference_k"] = 400.0
    c["degradation_activation_j_per_mol"] = 108700.0
    c["degradation_access_time_s"] = 1.5
    c["reaction_rate_per_s"] = 0.053
    c["reaction_reference_k"] = 463.15
    c["reaction_activation_j_per_mol"] = 175000.0
    c["precursor_yield"] = 0.90
    c["precursor_temperature_ref_k"] = 392.0
    c["precursor_yield_temperature_per_k"] = 0.045
    c["gas_yield"] = 0.18
    c["gas_yield_max"] = 0.18
    c["gas_yield_reference_k"] = 455.0
    c["gas_yield_temperature_per_k"] = 0.08
    c["gas_chemical_fraction"] = 0.34
    c["volatile_phase"] = {
        "initial_mass_kg": 0.0042,
        "liquid_cp": 1800.0,
        "density_kg_m3": 1200.0,
        "latent_j_per_kg": 500000.0,
        "boiling_temperature_k": 400.0,
        "saturation_reference_pa": 101325.0,
        "vapor_specific_r": 287.0,
        "relaxation_per_s": 10.0,
        "chemical_j_per_kg": 3500000.0,
    }
    # Valve opening near 130 C (p_sat(403K) + air ~ 2.4 bar abs => ~1.4 bar gauge)
    ch = m["vents"][0]["channel"]
    ch["opening_pressure_pa"] = 350000.0
    ch["damage_opening"]["valve"]["pressure_factor"] = 0.4
    return m


def apply_params(seed: dict, x: np.ndarray) -> dict:
    """x = [log_k1, ea1_kj, log_k2, ea2_kj, q_int_kj, f_gas, p_open_kpa]."""
    m = copy.deepcopy(seed)
    c = m["contents"]["conversion"]
    c["degradation_rate_per_s"] = float(math.exp(x[0]))
    c["degradation_activation_j_per_mol"] = float(x[1] * 1000.0)
    c["reaction_rate_per_s"] = float(math.exp(x[2]))
    c["reaction_activation_j_per_mol"] = float(x[3] * 1000.0)
    c["net_heat_j_per_kg"] = float(x[4] * 1000.0)
    c["gas_chemical_fraction"] = float(x[5])
    m["vents"][0]["channel"]["opening_pressure_pa"] = float(x[6] * 1000.0)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-nfev", type=int, default=20)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    demo = json.loads(DEMO_PATH.read_text())
    ncr_orig = json.loads(NCR_PRESET_PATH.read_text())
    seed = make_seed(ncr_orig)
    c0 = seed["contents"]["conversion"]
    x0 = np.array(
        [
            math.log(float(c0["degradation_rate_per_s"])),
            float(c0["degradation_activation_j_per_mol"]) / 1000.0,
            math.log(float(c0["reaction_rate_per_s"])),
            float(c0["reaction_activation_j_per_mol"]) / 1000.0,
            float(c0["net_heat_j_per_kg"]) / 1000.0,
            float(c0["gas_chemical_fraction"]),
            float(seed["vents"][0]["channel"]["opening_pressure_pa"]) / 1000.0,
        ],
        dtype=float,
    )
    lo = np.array([math.log(1e-6), 85.0, math.log(1e-3), 90.0, 500.0, 0.20, 150.0])
    hi = np.array([math.log(5e-3), 150.0, math.log(2.0), 185.0, 3500.0, 0.45, 2500.0])

    n = [0]

    def residuals(x: np.ndarray) -> np.ndarray:
        n[0] += 1
        m = apply_params(seed, x)
        r = eval_ncr_cuda(demo, m, duration_s=2400.0, max_dt_s=0.25)
        tv = r["T_vent_c"] if r["T_vent_c"] is not None else 350.0
        tr = r["T_runaway_c"] if r["T_runaway_c"] is not None else 400.0
        b10 = r["burst_10_90_s"] if r["burst_10_90_s"] is not None else 100.0
        res = np.array(
            [
                (tv - TARGETS["T_vent_c"]) / 3.0,
                (tr - TARGETS["T_runaway_c"]) / 4.0,
                (r["net_incell_kj"] - TARGETS["net_incell_kj_run050_fit"]) / 1.5,
                (r["gas_chem_kj"] - TARGETS["gas_chem_kj_air_r3"]) / 3.0,
                (b10 - TARGETS["burst_10_90_s"]) / 3.0,
                max(0.0, r["cal_1yr_pct"] - 1.5) * 4.0,
            ],
            dtype=float,
        )
        print(
            f"[{n[0]:02d}] Tvent={tv:.2f} Trun={tr:.2f} Tmax={r['T_shell_max_c']:.2f} "
            f"burst={b10:.1f}s Ecell={r['net_incell_kj']:.2f}kJ Er3={r['gas_chem_kj']:.2f}kJ "
            f"gas={r['total_gas_vapor_g']:.2f}g cal={r['cal_1yr_pct']:.2f}% ({r['wall_s']}s)"
        )
        return res

    opt = least_squares(residuals, x0, bounds=(lo, hi), diff_step=3e-2, max_nfev=args.max_nfev)
    m_best = apply_params(seed, opt.x)
    final_cuda = eval_ncr_cuda(demo, m_best, duration_s=2400.0, max_dt_s=0.10)
    print("\nFINAL NCR18650B SINGLE-CELL CUDA VERIFICATION (max_dt=0.10 s):")
    print(json.dumps(final_cuda, indent=2))

    holdout_err_pct = (
        abs(final_cuda["net_incell_kj"] - TARGETS["net_incell_kj_run051_holdout"])
        / TARGETS["net_incell_kj_run051_holdout"]
        * 100.0
    )
    print(f"Holdout NREL Run051 energy rel error: {holdout_err_pct:.2f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "campaign": "ncr18650b-runaway-cuda-20261123-r1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": "native CUDA (battery_sim_compile_experiment + battery_sim_chemistry_calibration_probe)",
        "targets": TARGETS,
        "frozen_electrothermal_source": str(NCR_PRESET_PATH.relative_to(ROOT)),
        "fitted_conversion": m_best["contents"]["conversion"],
        "fitted_vent": m_best["vents"][0],
        "final_cuda_verification": final_cuda,
        "holdout_nrel_run051_rel_error_pct": holdout_err_pct,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    REG_REPORT.write_text(json.dumps(report, indent=2) + "\n")

    if args.write:
        chem_doc = {
            "format_version": 1,
            "model_id": "panasonic-ncr18650b",
            "component": "panasonic-ncr18650b-runaway-chemistry-v1",
            "qualification": "candidate",
            "layer": "contents_conversion_chemistry",
            "campaign": "ncr18650b-runaway-cuda-20261123-r1",
            "scope": (
                "Single-cell Panasonic NCR18650B runaway chemistry calibrated directly on native CUDA "
                "against NREL BFD v2 Panasonic 18650-BE (Run050 fit / Run051 holdout) and UL FSRI Table 2 "
                "(T_vent=130 C, T_runaway=204 C) while keeping 3D CUDA 1-RC+Peltier+R(SOC)/R(T) frozen."
            ),
            "conversion": m_best["contents"]["conversion"],
            "vent": m_best["vents"][0],
            "cuda_verification": final_cuda,
            "holdout_nrel_run051_rel_error_pct": holdout_err_pct,
            "report": str(REG_REPORT.relative_to(ROOT)),
        }
        CHEM_OUT.write_text(json.dumps(chem_doc, indent=2) + "\n")
        print(f"Wrote {CHEM_OUT}")


if __name__ == "__main__":
    main()
