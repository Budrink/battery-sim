#!/usr/bin/env python3
"""One-experiment fixture transfer with frozen HG2 runaway chemistry.

Hypothesis (user): portable contents chemistry + one ARC stand description
should retarget another NMC cell without refitting Arrhenius laws.

Protocol:
1. Freeze HG2 `runaway-chemistry-v1` intensive kinetics (Ea, k_ref, tau, gas gates).
2. Score zero-refit HG2 absolute inventory on KIT Ohneseit NMC811 EXO markers.
3. Fit only fixture/geometry scales on cell1 EXO:
   arc_phi (bomb heat capacity multiplier), c_scale, m_scale, valve_pressure_factor.
4. Hold out cell2 EXO with the same fixture scales (zero further refit).

Simulation domain: post-onset ARC ODE from T0=112 °C (same domain as the HG2
FTRC chemistry fit). EXO files begin earlier (~76–86 °C) under HWS; the lumped
ODE does not represent seek/wait segments, so cold starts are excluded.

Primary gates (chemistry front): T_at_6c_min, T_at_48c_min.
Secondary diagnostics (peak/fixture): T_max_c, rate-based stage4_s.
Does not touch module-4x4 / FSRI059. Does not claim the Ohneseit cell is HG2.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_hg2_runaway_chemistry import R_GAS, simulate_arc

OUT = ROOT / "data/calibration/hg2-chemistry-fixture-transfer-20261123-r1"
REGISTRY = ROOT / "data/model-registry/reports/hg2-chemistry-fixture-transfer-20261123.json"
CHEM = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
T0_C = 112.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_exo(path: Path):
    text = path.read_bytes().decode("latin-1")
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
    a = np.asarray(rows, float)
    return a[:, 0], a[:, 1], a[:, 2]


def exo_markers(path: Path) -> dict:
    """EXO time column is minutes; rate column is °C/min."""
    t, T, r = load_exo(path)

    def first(thr):
        i = np.where(r >= thr)[0]
        return None if len(i) == 0 else float(T[i[0]])

    it = int(np.argmax(T))
    i48 = np.where(r >= 48.0)[0]
    stage4 = None
    if len(i48):
        after = np.where((t >= t[it]) & (r < 5.0))[0]
        t1 = t[after[0]] if len(after) else t[it]
        stage4 = float((t1 - t[i48[0]]) * 60.0)
    i02 = np.where(r >= 0.2)[0]
    return {
        "source": str(path.relative_to(ROOT)),
        "source_sha256": sha256_file(path),
        "T_file_start_c": float(T[0]),
        "T_onset_0p2c_min": float(T[i02[0]]) if len(i02) else None,
        "T_at_6c_min": first(6.0),
        "T_at_48c_min": first(48.0),
        "T_max_c": float(T.max()),
        "stage4_s": stage4,
        "r_max": float(r.max()),
        "stage4_definition": "minutes→seconds; from first r≥48 °C/min to first r<5 after Tmax",
    }


def chemistry_constants(chem: dict) -> dict:
    conv = chem["conversion"]
    r_in = 0.009 - 0.00015
    h_in = 0.065 - 2.0 * 0.00015
    v_contents = math.pi * r_in * r_in * h_in
    v_outer = math.pi * 0.009 * 0.009 * 0.065
    m_shell = (v_outer - v_contents) * 7800.0
    c_shell = m_shell * 500.0
    c_contents = 63.67965269007142
    m_react = float(conv["mass_kg"])
    m_vol = float(conv["volatile_phase"]["initial_mass_kg"])
    return {
        "m_react0": m_react,
        "m_vol0": m_vol,
        "c_ref0": c_contents + c_shell,
        "v_pore_free0": v_contents - m_react / 2300.0 - m_vol / 1200.0,
        "q_int": float(conv["net_heat_j_per_kg"]),
        "f_gas": float(conv["gas_chemical_fraction"]),
        "y_max": float(conv["gas_yield_max"]),
        "t_gas_ref": float(conv["gas_yield_reference_k"]),
        "b_gas": float(conv["gas_yield_temperature_per_k"]),
        "phi_ref": float(conv["precursor_yield"]),
        "t_phi_ref": float(conv["precursor_temperature_ref_k"]),
        "b_phi": float(conv["precursor_yield_temperature_per_k"]),
        "price": float(conv["full_charge_energy_j"]) / m_react,
        "opening_pressure_pa": 2500000.0,
        "p_kin": [
            math.log(float(conv["degradation_rate_per_s"])),
            float(conv["degradation_activation_j_per_mol"]) / 1000.0,
            math.log(float(conv["degradation_access_time_s"])),
            math.log(float(conv["reaction_rate_per_s"])),
            float(conv["reaction_activation_j_per_mol"]) / 1000.0,
        ],
    }


def apply_fixture(base: dict, arc_phi: float, c_scale: float, m_scale: float, valve_factor: float) -> dict:
    m_react = base["m_react0"] * m_scale
    m_vol = base["m_vol0"] * m_scale
    return {
        "m_react": m_react,
        "m_vol": m_vol,
        "c_ref": base["c_ref0"] * c_scale,
        "v_pore_free": max(1e-7, base["v_pore_free0"] * m_scale),
        "q_int": base["q_int"],
        "f_gas": base["f_gas"],
        "y_max": base["y_max"],
        "t_gas_ref": base["t_gas_ref"],
        "b_gas": base["b_gas"],
        "phi_ref": base["phi_ref"],
        "t_phi_ref": base["t_phi_ref"],
        "b_phi": base["b_phi"],
        "price": base["price"],
        "opening_pressure_pa": base["opening_pressure_pa"],
        "valve_pressure_factor": valve_factor,
        "arc_phi": arc_phi,
    }


def simulate_fixture_rate_stage4(base: dict, fixture: dict, *, soc: float, t_start_c: float) -> dict:
    """Same ODE as chemistry calibrate, but stage4 matches EXO rate definition."""
    const = apply_fixture(
        base,
        fixture["arc_phi"],
        fixture["c_scale"],
        fixture["m_scale"],
        fixture["valve_pressure_factor"],
    )
    (
        log_k1_390,
        ea1_kj,
        log_tau1,
        log_k2_463,
        ea2_kj,
    ) = base["p_kin"]
    k1_ref = math.exp(log_k1_390)
    ea1 = ea1_kj * 1000.0
    tau1 = math.exp(log_tau1)
    k2_ref = math.exp(log_k2_463)
    ea2 = ea2_kj * 1000.0

    m_react = const["m_react"]
    m_vol = const["m_vol"]
    c_ref = const["c_ref"]
    v_pore_free = const["v_pore_free"]
    q_int = const["q_int"]
    f_gas = const["f_gas"]
    y_max = const["y_max"]
    t_gas_ref = const["t_gas_ref"]
    b_gas = const["b_gas"]
    phi_ref = const["phi_ref"]
    t_phi_ref = const["t_phi_ref"]
    b_phi = const["b_phi"]
    price = const["price"]
    opening_pressure_pa = const["opening_pressure_pa"]
    valve_pressure_factor = const["valve_pressure_factor"]
    arc_phi = const["arc_phi"]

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
    T_at_6c_min = None
    T_at_48c_min = None
    t_at_48c_min = None
    t_stage4_done = None
    t_peak = None
    T_peak = -1e9
    prev_T, prev_t, prev_dTdt = T, t, 0.0
    m_air0 = 101325.0 * v_pore_free / (287.0 * 298.15)
    fuel_stage4 = None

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

        if T_at_6c_min is None and dTdt_min >= 6.0:
            frac = (6.0 - prev_dTdt) / max(dTdt_min - prev_dTdt, 1e-12)
            T_at_6c_min = (prev_T + frac * (T - prev_T)) - 273.15
        if T_at_48c_min is None and dTdt_min >= 48.0:
            frac = (48.0 - prev_dTdt) / max(dTdt_min - prev_dTdt, 1e-12)
            T_at_48c_min = (prev_T + frac * (T - prev_T)) - 273.15
            t_at_48c_min = prev_t + frac * (t - prev_t)
        if T > T_peak:
            T_peak = T
            t_peak = t
        if (
            t_at_48c_min is not None
            and t_stage4_done is None
            and t_peak is not None
            and t >= t_peak
            and dTdt_min < 5.0
            and prev_dTdt >= 5.0
        ):
            frac = (prev_dTdt - 5.0) / max(prev_dTdt - dTdt_min, 1e-12)
            t_stage4_done = (prev_t + frac * (t - prev_t)) - t_at_48c_min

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

        if t_at_48c_min is not None and fuel_stage4 is None and (A + Bc + Bd) < 0.05 * m_react:
            fuel_stage4 = t - t_at_48c_min
        if (A + Bc + Bd) < 1e-4 * m_react or t > 250000.0:
            break

    if t_at_48c_min is not None and t_stage4_done is None:
        t_stage4_done = t - t_at_48c_min

    return {
        "T_vent_c": T_vent_c or 999.0,
        "T_at_6c_min": T_at_6c_min or 999.0,
        "T_at_48c_min": T_at_48c_min or 999.0,
        "stage4_s": t_stage4_done or 999.0,
        "stage4_fuel_s": fuel_stage4 or 999.0,
        "T_max_c": T - 273.15,
    }


def gate(name, value, target, tol):
    err = abs(value - target)
    return {
        "name": name,
        "value": value,
        "target": target,
        "tol": tol,
        "abs_error": err,
        "pass": err <= tol,
    }


def pack(label, measured, sim):
    primary = [
        gate("T_at_6c_min", sim["T_at_6c_min"], measured["T_at_6c_min"], 8.0),
        gate("T_at_48c_min", sim["T_at_48c_min"], measured["T_at_48c_min"], 10.0),
    ]
    secondary = [
        gate("T_max_c", sim["T_max_c"], measured["T_max_c"], 40.0),
        gate("stage4_s", sim["stage4_s"], measured["stage4_s"], 15.0),
    ]
    return {
        "label": label,
        "measured": measured,
        "simulated": {
            k: sim[k]
            for k in ("T_at_6c_min", "T_at_48c_min", "T_max_c", "stage4_s", "stage4_fuel_s", "T_vent_c")
        },
        "primary_gates": primary,
        "secondary_gates": secondary,
        "primary_pass": all(g["pass"] for g in primary),
        "all_pass": all(g["pass"] for g in primary + secondary),
    }


def main() -> None:
    chem = json.loads(CHEM.read_text())
    base = chemistry_constants(chem)
    cell1 = ROOT / "data/experiments/kit-arc-18650-ohneseit-2025/raw/LIB_NMC811_18650_cell1.EXO"
    cell2 = ROOT / "data/experiments/kit-arc-18650-ohneseit-2025/raw/LIB_NMC811_18650_cell2.EXO"
    m1 = exo_markers(cell1)
    m2 = exo_markers(cell2)

    zero_fix = {"arc_phi": 1.0, "c_scale": 1.0, "m_scale": 1.0, "valve_pressure_factor": 0.60}
    zero_1 = simulate_fixture_rate_stage4(base, zero_fix, soc=1.0, t_start_c=T0_C)
    zero_2 = simulate_fixture_rate_stage4(base, zero_fix, soc=1.0, t_start_c=T0_C)
    # Cross-check fuel-stage4 against chemistry helper.
    fuel_check = simulate_arc(
        base["p_kin"],
        soc=1.0,
        constants={k: v for k, v in apply_fixture(base, 1.0, 1.0, 1.0, 0.6).items() if k != "arc_phi"},
        t_start_c=T0_C,
        arc_phi=1.0,
    )

    def residuals(x):
        arc_phi, c_scale, m_scale, valve = x
        fix = {
            "arc_phi": float(arc_phi),
            "c_scale": float(c_scale),
            "m_scale": float(m_scale),
            "valve_pressure_factor": float(valve),
        }
        sim = simulate_fixture_rate_stage4(base, fix, soc=1.0, t_start_c=T0_C)
        # Front cascade dominant; peak secondary (cannot close cell1/cell2 Tmax scatter with one fixture).
        return [
            (sim["T_at_6c_min"] - m1["T_at_6c_min"]) / 3.0,
            (sim["T_at_48c_min"] - m1["T_at_48c_min"]) / 3.0,
            (sim["T_max_c"] - m1["T_max_c"]) / 40.0,
            (sim["stage4_s"] - m1["stage4_s"]) / 20.0,
        ]

    x0 = [1.0, 1.0, 0.85, 0.60]
    res = least_squares(
        residuals,
        x0,
        bounds=([0.7, 0.7, 0.55, 0.40], [2.5, 2.2, 1.25, 0.90]),
        diff_step=1e-3,
        max_nfev=100,
    )
    fix = {
        "arc_phi": float(res.x[0]),
        "c_scale": float(res.x[1]),
        "m_scale": float(res.x[2]),
        "valve_pressure_factor": float(res.x[3]),
    }
    fit_1 = simulate_fixture_rate_stage4(base, fix, soc=1.0, t_start_c=T0_C)
    hold_2 = simulate_fixture_rate_stage4(base, fix, soc=1.0, t_start_c=T0_C)

    z1 = pack("zero_refit_cell1", m1, zero_1)
    z2 = pack("zero_refit_cell2", m2, zero_2)
    f1 = pack("fixture_fit_cell1", m1, fit_1)
    h2 = pack("fixture_holdout_cell2", m2, hold_2)

    report = {
        "campaign": "hg2-chemistry-fixture-transfer-20261123-r1",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis": (
            "Frozen HG2 runaway chemistry + one ARC fixture fit retargets another commercial "
            "NMC811 18650 EXO without refitting Arrhenius coefficients."
        ),
        "frozen_chemistry": f"examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json#sha256={sha256_file(CHEM)}",
        "simulation_t0_c": T0_C,
        "target_dataset": {
            "path": "data/experiments/kit-arc-18650-ohneseit-2025",
            "doi": "10.5281/zenodo.14956641",
            "note": "Ohneseit et al. commercial NMC811 18650 EXO; not claimed identical to LG HG2.",
        },
        "fit_cell": "LIB_NMC811_18650_cell1.EXO",
        "heldout_cell": "LIB_NMC811_18650_cell2.EXO",
        "free_fixture_parameters": list(fix.keys()),
        "frozen_parameters": [
            "degradation/reaction Arrhenius Ea and k_ref",
            "degradation_access_time",
            "net_heat_j_per_kg",
            "gas_chemical_fraction / gas_yield gates",
            "precursor yield law",
        ],
        "fitted_fixture": fix,
        "optimizer": {"cost": float(res.cost), "nfev": int(res.nfev), "status": int(res.status)},
        "measured_tmax_scatter_c": abs(m1["T_max_c"] - m2["T_max_c"]),
        "chemistry_fuel_stage4_crosscheck_s": fuel_check["stage4_s"],
        "zero_refit_hg2_inventory": {
            "fixture": zero_fix,
            "fit_cell": z1,
            "heldout_cell": z2,
        },
        "fixture_fit": {
            "fit_cell": f1,
            "heldout_cell": h2,
        },
        "verdict": {
            "front_cascade_zero_refit_fit_pass": z1["primary_pass"],
            "front_cascade_zero_refit_heldout_pass": z2["primary_pass"],
            "front_cascade_fixture_fit_pass": f1["primary_pass"],
            "front_cascade_fixture_heldout_pass": h2["primary_pass"],
            "full_markers_fixture_fit_pass": f1["all_pass"],
            "full_markers_fixture_heldout_pass": h2["all_pass"],
            "front_chemistry_transfer_supported": bool(z1["primary_pass"] and z2["primary_pass"]),
            "full_fixture_peak_transfer_supported": bool(f1["all_pass"] and h2["all_pass"]),
        },
        "limits": [
            "EXO files are exotherm-only (HWS seek segments omitted); Stage-3 duration not scored.",
            "ODE starts at T0=112 °C (chemistry domain); EXO file starts ~76–86 °C are outside this screen.",
            "Measured Tmax differs by ~75 K between cell1 and cell2; a single fixture cannot close both peaks.",
            "Rate-based stage4 on EXO (~5–8 s) is much shorter than the HG2 ODE peak (~37 s) under frozen enthalpy.",
            "Target cell mass/capacity not published in the EXO sidecar; m_scale absorbs inventory.",
            "Not a claim that HG2 chemistry is universal NMC811 — only a one-stand transfer screen.",
            "Protected contracts module-4x4 / fsri30-selfheat-selected-059 untouched.",
        ],
    }
    report["verdict"]["hypothesis_supported"] = report["verdict"]["front_chemistry_transfer_supported"]

    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2) + "\n"
    (OUT / "report.json").write_text(payload)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(payload)
    print(json.dumps(report["verdict"], indent=2))
    print("fitted_fixture", json.dumps(fix, indent=2))
    print("zero cell1 primary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in z1["primary_gates"]])
    print("zero cell2 primary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in z2["primary_gates"]])
    print("fit cell1 primary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in f1["primary_gates"]])
    print("hold cell2 primary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in h2["primary_gates"]])
    print("fit cell1 secondary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in f1["secondary_gates"]])
    print("hold cell2 secondary", [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in h2["secondary_gates"]])


if __name__ == "__main__":
    main()
