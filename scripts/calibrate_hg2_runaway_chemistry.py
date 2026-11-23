#!/usr/bin/env python3
"""Qualify HG2 single-cell runaway as portable *chemistry*, with fixture separated.

Builds on the existing unified-lifecycle R1/R2/ARC ODE and NREL FTRC energy ledger.
This campaign:

1. Declares an explicit chemistry vs fixture split (contents conversion vs ARC/FTRC stands).
2. Re-fits Arrhenius R1/R2 + gas yield so Stage-4 *runaway* (onset rate, burst duration,
   adiabatic peak) is a first-class chemistry target — not only vent/Stage-3 timing.
3. Keeps NREL total enthalpy and held-out Run104 ledger; shell thickness stays FTRC.
4. Freezes a candidate contents layer + fixture description without touching
   `module-4x4.json` or `fsri30-selfheat-selected-059.json`.

Electrical / aging priors are carried from unified-lifecycle-v3 (compatible seed).
"""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
R_GAS = 8.31446261815324
OUT = ROOT / "data/calibration/hg2-runaway-chemistry-20261123-r1"
CHEM_OUT = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
FIXTURE_OUT = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-fixture-arc-ftrc-v1.json"
UNIFIED_OUT = ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v4.json"
REGISTRY = ROOT / "data/model-registry/reports/hg2-runaway-chemistry-20261123.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def simulate_arc(params, *, soc, constants, t_start_c=112.0, arc_phi=1.0) -> dict:
    (
        log_k1_390,
        ea1_kj,
        log_tau1,
        log_k2_463,
        ea2_kj,
    ) = params
    k1_ref = math.exp(log_k1_390)
    ea1 = ea1_kj * 1000.0
    tau1 = math.exp(log_tau1)
    k2_ref = math.exp(log_k2_463)
    ea2 = ea2_kj * 1000.0

    m_react = constants["m_react"]
    m_vol = constants["m_vol"]
    c_ref = constants["c_ref"]
    v_pore_free = constants["v_pore_free"]
    q_int = constants["q_int"]
    f_gas = constants["f_gas"]
    y_max = constants["y_max"]
    t_gas_ref = constants["t_gas_ref"]
    b_gas = constants["b_gas"]
    phi_ref = constants["phi_ref"]
    t_phi_ref = constants["t_phi_ref"]
    b_phi = constants["b_phi"]
    price = constants["price"]
    opening_pressure_pa = constants["opening_pressure_pa"]
    valve_pressure_factor = constants["valve_pressure_factor"]

    T = 273.15 + t_start_c
    A = m_react * (1.0 - soc)
    Bc = m_react * soc
    Bd = 0.0
    Res = 0.0
    E_acc = 0.0
    evap_done = 0.0
    r2_gas_cum = 0.0
    vented = False
    T_vent_c = None
    t = 0.0
    t_117 = None
    T_at_6c_min = None
    T_at_48c_min = None
    t_at_48c_min = None
    t_stage4_done = None
    prev_T, prev_t, prev_dTdt = T, t, 0.0
    m_air0 = 101325.0 * v_pore_free / (287.0 * 298.15)

    for _ in range(90000):
        r_arr = k1_ref * math.exp(min(80.0, max(-80.0, ea1 / R_GAS * (1.0 / 390.15 - 1.0 / T))))
        r1 = r_arr / (1.0 + tau1 * r_arr) if tau1 > 0 else r_arr
        k2 = k2_ref * math.exp(min(80.0, max(-80.0, ea2 / R_GAS * (1.0 / 463.15 - 1.0 / T))))
        phi = min(1.0, max(0.0, phi_ref * math.exp(min(80.0, max(-80.0, b_phi * (T - t_phi_ref))))))
        y_eff = min(y_max, y_max * math.exp(min(80.0, max(-80.0, b_gas * (T - t_gas_ref)))))

        c_cell = (c_ref - m_react * 900.0 + (A + Bc + Bd) * 900.0 + Res * 800.0 - evap_done * 1800.0) * arc_phi
        p_solid = k2 * (Bd * q_int + E_acc) * (1.0 - f_gas)
        dTdt = p_solid / max(c_cell, 1.0)
        dTdt_min = dTdt * 60.0

        if not vented:
            p_sat = 101325.0 * math.exp(500000.0 / 287.0 * (1.0 / 400.0 - 1.0 / T))
            p_in = (m_air0 + r2_gas_cum) * 287.0 * T / v_pore_free + p_sat
            if (p_in - 101325.0) >= valve_pressure_factor * opening_pressure_pa:
                vented = True
                T_vent_c = T - 273.15

        if t_117 is None and T >= 273.15 + 117.0:
            frac = (273.15 + 117.0 - prev_T) / max(T - prev_T, 1e-12)
            t_117 = prev_t + frac * (t - prev_t)
        if T_at_6c_min is None and dTdt_min >= 6.0:
            frac = (6.0 - prev_dTdt) / max(dTdt_min - prev_dTdt, 1e-12)
            T_at_6c_min = (prev_T + frac * (T - prev_T)) - 273.15
        if T_at_48c_min is None and dTdt_min >= 48.0:
            frac = (48.0 - prev_dTdt) / max(dTdt_min - prev_dTdt, 1e-12)
            T_at_48c_min = (prev_T + frac * (T - prev_T)) - 273.15
            t_at_48c_min = prev_t + frac * (t - prev_t)

        prev_T, prev_t, prev_dTdt = T, t, dTdt_min
        dt = min(15.0, 0.15 / max(dTdt, 1e-5), 0.015 / max(r1 * (A + Bc) / m_react + k2 * Bd / m_react, 1e-7))
        dt = max(0.01, dt)

        healthy = A + Bc
        new_c = Bc * math.exp(-r1 * dt)
        r1_c = max(0.0, Bc - new_c)
        degraded = healthy * (-math.expm1(-r1 * dt))
        inert = (1.0 - phi) * degraded
        diff = abs(r1 - k2)
        feed = math.exp(-min(r1, k2) * dt) * (-math.expm1(-diff * dt) / diff if diff > 1e-12 else dt)
        decay = math.exp(-k2 * dt)
        new_bd = Bd * decay + phi * r1 * healthy * feed
        reacted = max(0.0, Bd + phi * degraded - new_bd)
        new_acc = E_acc * decay + price * phi * r1 * Bc * feed
        extra_rel = max(0.0, E_acc + price * phi * r1_c - new_acc)
        released = q_int * reacted + extra_rel
        solid_heat = (1.0 - f_gas) * released
        gen_gas = y_eff * reacted
        r2_gas_cum += gen_gas

        if vented:
            target_evap = m_vol * (1.0 / (1.0 + math.exp(-(T - 442.0) / 8.0)))
        else:
            p_sat = 101325.0 * math.exp(500000.0 / 287.0 * (1.0 / 400.0 - 1.0 / T))
            target_evap = min(m_vol, p_sat * v_pore_free / (287.0 * T))
        de_evap = max(0.0, target_evap - evap_done)
        evap_done += de_evap
        gen_gas_e = gen_gas * 1000.0 * (T - 300.0)
        net_heat = solid_heat - de_evap * 500000.0 - gen_gas_e

        A *= math.exp(-r1 * dt)
        Bc = new_c
        Bd = new_bd
        Res += inert + (1.0 - y_eff) * reacted
        E_acc = new_acc
        T += net_heat / max(c_cell, 1.0)
        t += dt

        if t_at_48c_min is not None and t_stage4_done is None and (A + Bc + Bd) < 0.05 * m_react:
            t_stage4_done = t - t_at_48c_min
        if (A + Bc + Bd) < 1e-4 * m_react or t > 250000.0:
            break

    r1_25 = k1_ref * math.exp(ea1 / R_GAS * (1.0 / 390.15 - 1.0 / 298.15))
    cal_1yr_pct = 100.0 * (1.0 - math.exp(-r1_25 * 365.25 * 86400.0))
    dur_stage3_min = ((t_at_48c_min - (t_117 or 0.0)) / 60.0) if t_at_48c_min else 9999.0
    return {
        "cal_1yr_pct": cal_1yr_pct,
        "dur_stage3_min": dur_stage3_min,
        "T_vent_c": T_vent_c or 999.0,
        "T_at_6c_min": T_at_6c_min or 999.0,
        "T_at_48c_min": T_at_48c_min or 999.0,
        "stage4_s": t_stage4_done or 999.0,
        "T_max_c": T - 273.15,
        "total_gas_vapor_g": (evap_done + r2_gas_cum) * 1000.0,
    }


def gate(name: str, value: float, target: float, tol: float) -> dict:
    err = abs(value - target)
    return {
        "name": name,
        "value": value,
        "target": target,
        "tol": tol,
        "abs_error": err,
        "pass": err <= tol,
    }


def main() -> None:
    prior = json.loads((ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json").read_text())
    ftrc_report = json.loads((ROOT / "data/calibration/hg2-nrel-ftrc-20261121-r1/report.json").read_text())
    arc_bench = json.loads(
        (ROOT / "data/experiments/hg2-ifpen-ineris-arc-2019/raw/nguyen2019_lg_hg2_arc_benchmarks.json").read_text()
    )
    fit100 = arc_bench["fit_benchmarks_100pct_soc"]
    hold50 = arc_bench["heldout_soc_check_50pct_soc"]

    # Geometry / capacity priors (FTRC shell + KIT contents C) — fixture/geometry, not free chemistry.
    r_in = 0.009 - 0.00015
    h_in = 0.065 - 2.0 * 0.00015
    v_contents = math.pi * r_in * r_in * h_in
    v_outer = math.pi * 0.009 * 0.009 * 0.065
    m_shell = (v_outer - v_contents) * 7800.0
    c_shell = m_shell * 500.0
    c_contents = 63.67965269007142
    c_ref = c_contents + c_shell
    m_react = 0.024
    m_vol = 0.0042
    v_pore_free = v_contents - m_react / 2300.0 - m_vol / 1200.0

    e_total_net_j = ftrc_report["fit_summary"]["corrected_total_energy_kj_mean"] * 1000.0
    m_gas_vapor_total_kg = ftrc_report["fit_summary"]["unrecovered_gas_vapor_mass_g_mean"] / 1000.0
    m_r2_gas_target_kg = m_gas_vapor_total_kg - m_vol
    latent_j = m_vol * 500000.0
    e_chg_100 = 38880.0
    q_vol_chem = 3500000.0
    e_vol_fuel = m_vol * q_vol_chem
    y_max = m_r2_gas_target_kg / m_react * 1.042
    price = e_chg_100 / m_react

    def apply_incell(target_incell_net_100_j: float) -> dict:
        e_r2 = (e_total_net_j - target_incell_net_100_j) - e_vol_fuel
        if e_r2 < 5e3:
            raise ValueError(f"Vented R2 fuel budget collapsed: {e_r2}")
        e_pool = (target_incell_net_100_j + latent_j) + e_r2
        return {
            "target_incell_net_100_j": target_incell_net_100_j,
            "e_r2_gas_fuel": e_r2,
            "e_pool_100": e_pool,
            "q_int": (e_pool - e_chg_100) / m_react,
            "f_gas": e_r2 / e_pool,
        }

    # Compatible seed from v3 Arrhenius coefficients.
    p0 = [
        math.log(float(prior["conversion"]["degradation_rate_per_s"])),
        float(prior["conversion"]["degradation_activation_j_per_mol"]) / 1000.0,
        math.log(float(prior["conversion"]["degradation_access_time_s"])),
        math.log(float(prior["conversion"]["reaction_rate_per_s"])),
        float(prior["conversion"]["reaction_activation_j_per_mol"]) / 1000.0,
    ]

    def fit_for_incell(target_incell_net_100_j: float):
        part = apply_incell(target_incell_net_100_j)
        constants = {
            "m_react": m_react,
            "m_vol": m_vol,
            "c_ref": c_ref,
            "v_pore_free": v_pore_free,
            "q_int": part["q_int"],
            "f_gas": part["f_gas"],
            "y_max": y_max,
            "t_gas_ref": 455.0,
            "b_gas": 0.065,
            "phi_ref": 0.90,
            "t_phi_ref": 392.0,
            "b_phi": 0.045,
            "price": price,
            "opening_pressure_pa": 2500000.0,
            "valve_pressure_factor": 0.60,
        }

        def residuals(p):
            r100 = simulate_arc(p, soc=1.0, constants=constants)
            return [
                (r100["dur_stage3_min"] - fit100["stage3_reversible_duration_min"]) / 5.0,
                (r100["T_at_6c_min"] - fit100["first_venting_temp_degc"]) / 2.5,
                (r100["T_at_48c_min"] - fit100["t3_accelerated_runaway_onset_degc"]) / 2.0,
                (r100["stage4_s"] - fit100["stage4_explosive_duration_s"]) / 1.5,
                (r100["T_max_c"] - fit100["tmax_adiabatic_degc"]) / 6.0,
                # Keep room-temperature R1 fade below the established unified <2%/yr screen.
                max(0.0, r100["cal_1yr_pct"] - 1.2) * 3.0,
            ]

        res_local = least_squares(
            residuals,
            p0,
            diff_step=1e-3,
            bounds=(
                [math.log(1e-7), 85.0, math.log(0.05), math.log(1e-4), 60.0],
                [math.log(1e-3), 165.0, math.log(25.0), math.log(2.0), 185.0],
            ),
            max_nfev=160,
        )
        p = res_local.x
        best_bgas = constants["b_gas"]
        best_vent_err = 1e9
        for cand in [0.035 + 0.005 * i for i in range(30)]:
            constants["b_gas"] = cand
            sim = simulate_arc(p, soc=1.0, constants=constants)
            err = abs(sim["T_vent_c"] - fit100["first_venting_temp_degc"])
            if err < best_vent_err:
                best_vent_err = err
                best_bgas = cand
        constants["b_gas"] = best_bgas
        arc = simulate_arc(p, soc=1.0, constants=constants)
        return res_local, p, constants, part, arc

    # 1D search on in-cell enthalpy so Stage-4 peak lands near 615 C.
    best = None
    for target in [30800.0, 31200.0, 31600.0, 32000.0, 32400.0]:
        try:
            res_i, p_i, const_i, part_i, arc_i = fit_for_incell(target)
        except ValueError:
            continue
        score = (
            abs(arc_i["T_max_c"] - fit100["tmax_adiabatic_degc"])
            + 0.15 * abs(arc_i["stage4_s"] - fit100["stage4_explosive_duration_s"])
            + 2.0 * max(0.0, arc_i["cal_1yr_pct"] - 1.5)
        )
        if best is None or score < best[0]:
            best = (score, res_i, p_i, const_i, part_i, arc_i, target)
    if best is None:
        raise SystemExit("No feasible in-cell enthalpy bracket")
    _, res, p, constants, part, arc_100, target_incell_net_100_j = best
    q_int = part["q_int"]
    f_gas = part["f_gas"]
    e_r2_gas_fuel = part["e_r2_gas_fuel"]
    e_pool_100 = part["e_pool_100"]
    arc_50 = simulate_arc(p, soc=0.5, constants=constants)

    conversion = {
        "chemistry": "r1-r2-r3",
        "mass_kg": m_react,
        "reactant_cp": 900.0,
        "activated_cp": 900.0,
        "residue_cp": 800.0,
        "net_heat_j_per_kg": q_int,
        "full_charge_energy_j": e_chg_100,
        "degradation_rate_per_s": math.exp(p[0]),
        "degradation_reference_k": 390.15,
        "degradation_activation_j_per_mol": p[1] * 1000.0,
        "degradation_access_time_s": math.exp(p[2]),
        "reaction_rate_per_s": math.exp(p[3]),
        "reaction_reference_k": 463.15,
        "reaction_activation_j_per_mol": p[4] * 1000.0,
        "charge_conversion_per_nominal_charge": 1.0,
        "charge_degradation_per_nominal_charge": float(prior["conversion"]["charge_degradation_per_nominal_charge"]),
        "precursor_yield": constants["phi_ref"],
        "precursor_temperature_ref_k": constants["t_phi_ref"],
        "precursor_yield_temperature_per_k": constants["b_phi"],
        "gas_yield": y_max,
        "gas_yield_max": y_max,
        "gas_yield_reference_k": constants["t_gas_ref"],
        "gas_yield_temperature_per_k": constants["b_gas"],
        "gas_chemical_fraction": f_gas,
        "residue_conductivity": [1.0, 1.0, 1.0],
        "volatile_phase": deepcopy(prior["conversion"]["volatile_phase"]),
    }
    conversion["volatile_phase"]["chemical_j_per_kg"] = q_vol_chem

    vent = {
        "opening_pressure_pa": constants["opening_pressure_pa"],
        "valve_pressure_factor": constants["valve_pressure_factor"],
        "valve_gauge_threshold_pa": constants["opening_pressure_pa"] * constants["valve_pressure_factor"],
        "layer": "fixture_mechanical_valve",
        "note": "1.5 MPa gauge safety-vent threshold is a mechanical fixture/can property, not R1/R2 chemistry.",
    }

    gates = [
        gate("stage3_min", arc_100["dur_stage3_min"], fit100["stage3_reversible_duration_min"], 6.0),
        gate("T_vent_c", arc_100["T_vent_c"], fit100["first_venting_temp_degc"], 4.0),
        gate("T_at_6c_min", arc_100["T_at_6c_min"], fit100["first_venting_temp_degc"], 5.0),
        gate("T_at_48c_min", arc_100["T_at_48c_min"], fit100["t3_accelerated_runaway_onset_degc"], 5.0),
        gate("stage4_s", arc_100["stage4_s"], fit100["stage4_explosive_duration_s"], 5.0),
        gate("T_max_c", arc_100["T_max_c"], fit100["tmax_adiabatic_degc"], 25.0),
        {
            "name": "calendar_1yr_pct_lt_2p0",
            "value": arc_100["cal_1yr_pct"],
            "target": 2.0,
            "tol": None,
            "pass": arc_100["cal_1yr_pct"] < 2.0,
            "note": "Same screen as tests/test_hg2_unified_lifecycle.py; runaway refit must not reopen room-temp fade.",
        },
        {
            "name": "soc50_stage3_longer",
            "value": arc_50["dur_stage3_min"],
            "target": arc_100["dur_stage3_min"],
            "tol": None,
            "pass": arc_50["dur_stage3_min"] > arc_100["dur_stage3_min"],
        },
        {
            "name": "soc50_runaway_onset_higher",
            "value": arc_50["T_at_48c_min"],
            "target": arc_100["T_at_48c_min"],
            "tol": None,
            "pass": arc_50["T_at_48c_min"] > arc_100["T_at_48c_min"],
        },
        {
            "name": "ftrc_total_energy_heldout_pct",
            "value": (e_total_net_j / 1000.0 - ftrc_report["check_summary"]["corrected_total_energy_kj_mean"])
            / ftrc_report["check_summary"]["corrected_total_energy_kj_mean"]
            * 100.0,
            "target": 0.0,
            "tol": 5.0,
            "pass": abs(
                (e_total_net_j / 1000.0 - ftrc_report["check_summary"]["corrected_total_energy_kj_mean"])
                / ftrc_report["check_summary"]["corrected_total_energy_kj_mean"]
                * 100.0
            )
            <= 5.0,
        },
    ]
    all_pass = all(g["pass"] for g in gates)

    fixture = {
        "format_version": 1,
        "model_id": "lg-inr18650hg2",
        "component": "lg-inr18650hg2-runaway-fixture-arc-ftrc-v1",
        "qualification": "candidate" if all_pass else "failed_gates",
        "layer": "fixture",
        "stands": {
            "ifpen_hws_arc": {
                "dataset": "hg2-ifpen-ineris-arc-2019",
                "doi": arc_bench["doi"],
                "instrument": arc_bench["instrument"],
                "mode": "Heat-Wait-Seek quasi-adiabatic",
                "sensitivity_degc_per_min": 0.03,
                "bath_model": "adiabatic_phi=1 (no external heat loss identified)",
                "identifies": [
                    "mechanical vent pressure threshold timing (with chemistry gas yield)",
                    "not contents Arrhenius alone without chemistry layer",
                ],
                "does_not_identify": [
                    "NREL cartridge-heater trigger boundary",
                    "module cascade gas routes",
                ],
            },
            "nrel_sftrc": {
                "dataset": "nrel-battery-failure-databank-v2",
                "doi": "10.1016/j.jpowsour.2024.234106",
                "atmosphere": "nitrogen calorimeter",
                "trigger": "~950 W external cartridge heaters",
                "identifies": [
                    "shell thickness 150 um",
                    "bottom vent absence",
                    "total runaway+fuel enthalpy and ejecta/gas mass split",
                ],
                "does_not_identify": [
                    "adiabatic HWS Arrhenius onset slope",
                ],
            },
        },
        "mechanical_valve": vent,
        "shell_from_ftrc": {
            "thickness_m": 0.00015,
            "material_id": "lg-hg2-steel-can-150um",
            "bottom_vent_designed": False,
        },
    }

    chemistry = {
        "format_version": 1,
        "model_id": "lg-inr18650hg2",
        "component": "lg-inr18650hg2-runaway-chemistry-v1",
        "qualification": "candidate" if all_pass else "failed_gates",
        "native_installed": False,
        "layer": "contents_conversion_chemistry",
        "parent_unified": f"examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json#sha256={sha256_file(ROOT / 'examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json')}",
        "scope": (
            "Portable HG2 contents R1/R2/R3 conversion + runaway enthalpy partition calibrated to "
            "IFPEN HWS-ARC milestones (including Stage-4 runaway) and NREL S-FTRC energy/mass ledger. "
            "Shell thickness/valve pressure thresholds are fixture/mechanical. Not a module cascade law."
        ),
        "conversion": conversion,
        "energy_ledger_100soc": {
            "incell_solid_gross_kj": (target_incell_net_100_j + latent_j) / 1000.0,
            "incell_solid_net_kj": target_incell_net_100_j / 1000.0,
            "vented_r2_gas_fuel_kj": e_r2_gas_fuel / 1000.0,
            "vented_volatile_vapor_fuel_kj": e_vol_fuel / 1000.0,
            "vented_total_fuel_kj": (e_r2_gas_fuel + e_vol_fuel) / 1000.0,
            "total_net_runaway_plus_combustion_kj": e_total_net_j / 1000.0,
            "nrel_sftrc_heldout_run104_kj": ftrc_report["check_summary"]["corrected_total_energy_kj_mean"],
            "nrel_sftrc_heldout_rel_error_pct": (
                (e_total_net_j / 1000.0 - ftrc_report["check_summary"]["corrected_total_energy_kj_mean"])
                / ftrc_report["check_summary"]["corrected_total_energy_kj_mean"]
                * 100.0
            ),
        },
        "arc_100soc_fit": arc_100,
        "arc_50soc_heldout_check": arc_50,
        "literature_targets_100soc": fit100,
        "literature_targets_50soc": hold50,
        "gates": gates,
        "all_gates_pass": all_pass,
        "optimizer": {
            "cost": float(res.cost),
            "nfev": int(res.nfev),
            "status": int(res.status),
            "seed": "unified-lifecycle-v3 Arrhenius coefficients",
        },
    }

    unified = deepcopy(prior)
    unified["component"] = "unified-electrothermal-rc-peltier-aging-arc-ftrc"
    unified["qualification"] = "candidate" if all_pass else "failed_gates"
    unified["parent_component"] = (
        f"examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json#sha256="
        f"{sha256_file(ROOT / 'examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json')}"
    )
    unified["conversion"] = conversion
    unified["vent"] = {k: vent[k] for k in ("opening_pressure_pa", "valve_pressure_factor", "valve_gauge_threshold_pa")}
    unified["verification_summary"]["arc_100soc_fit"] = arc_100
    unified["verification_summary"]["arc_50soc_heldout_check"] = arc_50
    unified["verification_summary"]["energy_ledger_100soc"] = chemistry["energy_ledger_100soc"]
    unified["verification_summary"]["runaway_chemistry_gates"] = gates
    unified["verification_summary"]["runaway_chemistry_all_gates_pass"] = all_pass
    unified["verification_summary"]["layer_split"] = {
        "chemistry_component": "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json",
        "fixture_component": "examples/battery-models/lg-inr18650hg2-runaway-fixture-arc-ftrc-v1.json",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "campaign": "hg2-runaway-chemistry-20261123-r1",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "parameters_refitted": True,
        "refit_scope": "contents conversion Arrhenius + gas-yield temperature gate + in-cell/vented enthalpy partition",
        "frozen_priors": [
            "electrical table / 1-RC / Peltier from unified-lifecycle-v3",
            "KIT charge_degradation_per_nominal_charge",
            "NREL total enthalpy mean and shell thickness",
            "volatile chemical_j_per_kg=3.5 MJ/kg mixed-pack convention",
        ],
        "protected_untouched": [
            "examples/contracts/module-4x4.json",
            "examples/contracts/fsri30-selfheat-selected-059.json",
        ],
        "all_gates_pass": all_pass,
        "chemistry": chemistry,
        "fixture": fixture,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "gates.json").write_text(json.dumps({"all_pass": all_pass, "gates": gates}, indent=2) + "\n")
    CHEM_OUT.write_text(json.dumps(chemistry, indent=2) + "\n")
    FIXTURE_OUT.write_text(json.dumps(fixture, indent=2) + "\n")
    UNIFIED_OUT.write_text(json.dumps(unified, indent=2) + "\n")
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps({"all_gates_pass": all_pass, "arc_100": arc_100, "gates": gates}, indent=2))
    if not all_pass:
        raise SystemExit("Runaway chemistry gates failed")


if __name__ == "__main__":
    main()
