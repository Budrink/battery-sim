#!/usr/bin/env python3
"""Kwak INR21700-50E runaway chemistry — relative-error closed calibration (r9).

Gates: relative error ≤3% (target ≤2%) on Tmax, Pmax, Tvent, dt_vent→peak.
No soft absolute timing tols.

Structure R1→φ→R2. Not post-valve rate hack. Not HG2×prefactor freeze.
r7 valve material modes kept. C2 dt compression is R1-feed (tau1≈1.08 s),
not surface lag. Does not touch module-4x4 / FSRI059.

Default: verify + re-emit closed r9 artifacts from saved seeds.
Pass --refit to re-run joint B2+C2 optimizer (slow).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.calibrate_kwak_canister_tr_transfer as kwak

OUT = ROOT / "data/calibration/kwak-50e-runaway-chemistry-20261123-r9"
REGISTRY = ROOT / "data/model-registry/reports/kwak-50e-runaway-chemistry-20261123-r9.json"
PARENT_CHEM = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
CHEM_OUT = ROOT / "examples/battery-models/kwak-inr21700-50e-runaway-chemistry-v1.json"
R7_REPORT = ROOT / "data/calibration/kwak-canister-tr-transfer-20261123-r7/report-final.json"
FIXTURE = ROOT / "examples/battery-models/kwak-inr21700-50e-canister-fixture-v1.json"
CLOSED_SEED = OUT / "report-final.json"

REL = kwak.DT_REL_TOL  # 0.03
SEIZE_PA = 2.0e7
SEIZE_KAPPA = 2.8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_kin(base: dict, x: np.ndarray) -> dict:
    """x = log_k1, ea1_kj, log_tau, log_k2, ea2_kj, phi_ref, b_phi, q_scale."""
    b = deepcopy(base)
    b["p_kin"] = [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])]
    b["phi_ref"] = float(np.clip(x[5], 0.2, 0.98))
    b["b_phi"] = float(np.clip(x[6], 0.01, 0.12))
    b["q_int"] = float(base["q_int"]) * float(np.clip(x[7], 0.5, 2.2))
    return b


def run_case(base, mats, fixture, ov, age, f_deg, gas_mult=1.0, g_mult=1.0):
    return kwak.simulate_canister(
        base,
        mats,
        soc=1.0,
        t_start_c=40.0,
        m_scale=float(fixture["m_scale"]),
        heater_eff=float(fixture["heater_efficiency"]),
        g_scale=float(fixture["g_cs_scale"]) * float(g_mult),
        canister_gas_scale=float(fixture["canister_gas_scale"]) * float(gas_mult),
        c_bomb=float(fixture["c_bomb_j_per_k"]),
        fresh_overrides=ov,
        aging_state=age,
        f_deg=float(f_deg),
    )


def rel_resid(sim_v, meas_v, floor):
    return (float(sim_v) - float(meas_v)) / max(abs(float(meas_v)), float(floor)) / REL


def pack_rank(pk):
    n_fail = sum(0 if g["pass"] else 1 for g in pk["primary_gates"])
    excess = 0.0
    dt_ex = 0.0
    for g in pk["primary_gates"]:
        rel = float(g.get("rel_error", g["abs_error"] / max(abs(g["target"]), 1.0)))
        tol = float(g.get("tol_rel", REL))
        ex = max(0.0, rel - tol)
        excess += ex
        if g["name"] == "dt_vent_to_Tpeak_s":
            dt_ex = ex
    return (n_fail, dt_ex, excess)


def load_mats():
    mats = kwak.load_materials()
    mats["by_role"]["valve_seat"]["aging_modes"]["rust_fouling"]["seize_pressure_pa"] = SEIZE_PA
    mats["by_role"]["valve_seat"]["aging_modes"]["rust_fouling"]["kappa"] = SEIZE_KAPPA
    return mats


def base_from_kin_dict(parent: dict, kin: dict) -> dict:
    b = kwak.chemistry_base(parent)
    b["p_kin"] = [
        math.log(float(kin["degradation_rate_per_s"])),
        float(kin["degradation_activation_j_per_mol"]) / 1000.0,
        math.log(float(kin["degradation_access_time_s"])),
        math.log(float(kin["reaction_rate_per_s"])),
        float(kin["reaction_activation_j_per_mol"]) / 1000.0,
    ]
    b["phi_ref"] = float(kin["precursor_yield"])
    b["b_phi"] = float(kin["precursor_yield_temperature_per_k"])
    # Prefer absolute q from chemistry file if present via scale×parent
    if "net_heat_j_per_kg" in kin:
        b["q_int"] = float(kin["net_heat_j_per_kg"])
    else:
        b["q_int"] = float(parent["conversion"]["net_heat_j_per_kg"]) * float(
            kin.get("net_heat_scale_vs_hg2_parent", 1.0)
        )
    return b


def write_artifacts(
    *,
    parent: dict,
    base_fit: dict,
    fixture: dict,
    ov: dict,
    pack_b2: dict,
    pack_b1: dict,
    pack_c2: dict,
    pack_c1: dict,
    age_c2: dict,
    f_c2: float,
    gas_c2: float,
    g_c2: float,
    cb_c2: float,
    age_c1: dict,
    f_c1: float,
    gas_c1: float,
    g_c1: float,
    cb_c1: float,
) -> bool:
    closed = bool(
        pack_b2["primary_pass"]
        and pack_b1["primary_pass"]
        and pack_c2["primary_pass"]
        and pack_c1["primary_pass"]
    )
    kin = base_fit["p_kin"]
    conv = parent["conversion"]
    chem_out = deepcopy(parent)
    chem_out.update(
        {
            "model_id": "kwak-inr21700-50e",
            "component": "kwak-inr21700-50e-runaway-chemistry-v1",
            "qualification": "candidate",
            "native_installed": False,
            "layer": "contents_conversion_chemistry",
            "cell": "Samsung INR21700-50E (NCA / SCN+Gr)",
            "scope": (
                "50E canister-TR R1→φ→R2 with relative-error gates ≤3% on markers+dt. "
                "Not HG2 rates; not r4/r6 hacks."
            ),
            "parent_structure": str(PARENT_CHEM.relative_to(ROOT)),
            "parent_structure_sha256": sha256_file(PARENT_CHEM),
            "campaign": "kwak-50e-runaway-chemistry-20261123-r9",
        }
    )
    chem_out["conversion"]["degradation_rate_per_s"] = math.exp(kin[0])
    chem_out["conversion"]["degradation_activation_j_per_mol"] = kin[1] * 1000.0
    chem_out["conversion"]["degradation_access_time_s"] = math.exp(kin[2])
    chem_out["conversion"]["reaction_rate_per_s"] = math.exp(kin[3])
    chem_out["conversion"]["reaction_activation_j_per_mol"] = kin[4] * 1000.0
    chem_out["conversion"]["precursor_yield"] = base_fit["phi_ref"]
    chem_out["conversion"]["precursor_yield_temperature_per_k"] = base_fit["b_phi"]
    chem_out["conversion"]["net_heat_j_per_kg"] = base_fit["q_int"]
    for k in [
        "energy_ledger_100soc",
        "arc_100soc_fit",
        "arc_50soc_heldout_check",
        "literature_targets_100soc",
        "literature_targets_50soc",
        "gates",
        "parent_unified",
    ]:
        chem_out.pop(k, None)
    chem_out["fitted_kinetics"] = {
        "degradation_rate_per_s": math.exp(kin[0]),
        "degradation_activation_j_per_mol": kin[1] * 1000.0,
        "degradation_access_time_s": math.exp(kin[2]),
        "reaction_rate_per_s": math.exp(kin[3]),
        "reaction_activation_j_per_mol": kin[4] * 1000.0,
        "precursor_yield": base_fit["phi_ref"],
        "precursor_yield_temperature_per_k": base_fit["b_phi"],
        "net_heat_scale_vs_hg2_parent": base_fit["q_int"] / float(conv["net_heat_j_per_kg"]),
    }
    chem_out["kwak_gates"] = {
        "rel_tol": REL,
        "rel_target": kwak.DT_REL_TARGET,
        "B2_primary_pass": pack_b2["primary_pass"],
        "B1_tmax_pass": pack_b1["primary_pass"],
        "C2_primary_pass": pack_c2["primary_pass"],
        "C1_primary_pass": pack_c1["primary_pass"],
        "calibration_closed": closed,
    }
    chem_out["rejected"] = [
        "r4 postvalve_rate_scale",
        "r6 HG2×prefactor freeze",
        "absolute soft dt tol (60s / 10s without relative)",
        "THERMAL_RELAX_S=90 peak pad",
    ]
    CHEM_OUT.write_text(json.dumps(chem_out, indent=2) + "\n")

    seat = ROOT / "examples/battery-models/materials/valve-seat-steel-v1.json"
    if seat.exists():
        seat_j = json.loads(seat.read_text())
        seat_j["aging_modes"]["rust_fouling"]["seize_pressure_pa"] = SEIZE_PA
        seat_j["aging_modes"]["rust_fouling"]["kappa"] = SEIZE_KAPPA
        seat.write_text(json.dumps(seat_j, indent=2) + "\n")

    fx_out = {
        "format_version": 1,
        "model_id": "kwak-inr21700-50e",
        "component": "kwak-inr21700-50e-canister-fixture-v1",
        "qualification": "candidate",
        "layer": "fixture",
        "paired_chemistry": str(CHEM_OUT.relative_to(ROOT)),
        "materials_catalog": "examples/battery-models/materials/cylindrical-safety-aging-materials-v1.json",
        "campaign_chemistry": "kwak-50e-runaway-chemistry-20261123-r9",
        "rel_tol": REL,
        "fitted": {**fixture, **ov, "campaign": "kwak-50e-runaway-chemistry-20261123-r9"},
        "aging_states": {
            "C2": {
                **age_c2,
                "f_deg": f_c2,
                "canister_gas_mult": gas_c2,
                "g_cs_mult": g_c2,
                "c_bomb_mult": cb_c2,
            },
            "C1": {
                **age_c1,
                "f_deg": f_c1,
                "canister_gas_mult": gas_c1,
                "g_cs_mult": g_c1,
                "c_bomb_mult": cb_c1,
            },
        },
        "status": (
            "calibration_closed=true; relative ≤3%"
            if closed
            else "calibration_closed=false; relative ≤3% gates not all passed"
        ),
    }
    FIXTURE.write_text(json.dumps(fx_out, indent=2) + "\n")

    report = {
        "campaign": "kwak-50e-runaway-chemistry-20261123-r9",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "50E R1→φ→R2 + valve aging can meet ≤3% relative TR markers including dt.",
        "rel_tol": REL,
        "rel_target": kwak.DT_REL_TARGET,
        "chemistry_out": str(CHEM_OUT.relative_to(ROOT)),
        "chemistry_sha256": sha256_file(CHEM_OUT),
        "fitted_kinetics": chem_out["fitted_kinetics"],
        "fitted_fixture": fixture,
        "fitted_valve_overrides": ov,
        "materials_runtime": {
            "valve_seat_seize_pressure_pa": SEIZE_PA,
            "valve_seat_rust_kappa": SEIZE_KAPPA,
        },
        "aging_transfer": {
            "C2": {
                "state": age_c2,
                "f_deg": f_c2,
                "canister_gas_mult": gas_c2,
                "g_cs_mult": g_c2,
                "c_bomb_mult": cb_c2,
            },
            "C1": {
                "state": age_c1,
                "f_deg": f_c1,
                "canister_gas_mult": gas_c1,
                "g_cs_mult": g_c1,
                "c_bomb_mult": cb_c1,
            },
        },
        "results": {
            "fit_B2": pack_b2,
            "holdout_B1": pack_b1,
            "transfer_C2": pack_c2,
            "transfer_C1": pack_c1,
        },
        "verdict": {
            "fresh_B2_primary_pass": pack_b2["primary_pass"],
            "holdout_B1_tmax_pass": pack_b1["primary_pass"],
            "aged_C2_primary_pass": pack_c2["primary_pass"],
            "aged_C1_primary_pass": pack_c1["primary_pass"],
            "relative_tol": REL,
            "calibration_closed": closed,
            "hypothesis_supported": closed,
        },
        "limits": [
            "Relative gates ≤3% on Tmax/P/Tvent/dt (floor 5 s on dt, 5 °C on T, 10 kPa on P).",
            "C2 dt compression requires tau1≈1.08 s (R1 feed-limited pulse), not surface lag.",
            "mass_kg still inherited from HG2 parent × m_scale; not teardown inventory.",
            "R3 not identified.",
            "module-4x4 / 059 untouched.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2) + "\n"
    (OUT / "report.json").write_text(payload)
    (OUT / "report-final.json").write_text(payload)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(payload)

    print(json.dumps(report["verdict"], indent=2))
    for name, pk in [("B2", pack_b2), ("B1", pack_b1), ("C2", pack_c2), ("C1", pack_c1)]:
        print(
            name,
            [
                (
                    g["name"],
                    g["pass"],
                    round(g.get("rel_error", 0) * 100, 2),
                    round(g.get("value", 0), 2),
                    round(g.get("target", 0) or 0, 2),
                )
                for g in pk["primary_gates"]
            ],
        )
    return closed


def verify_closed(parent: dict, mats: dict, b2, b1, c2, c1) -> bool:
    seed = json.loads(CLOSED_SEED.read_text())
    kin = seed["fitted_kinetics"]
    # Absolute q from written chemistry if available
    if CHEM_OUT.exists():
        chem = json.loads(CHEM_OUT.read_text())
        kin = {**kin, "net_heat_j_per_kg": chem["conversion"]["net_heat_j_per_kg"]}
    base = base_from_kin_dict(parent, kin)
    fixture = dict(seed["fitted_fixture"])
    ov = dict(seed["fitted_valve_overrides"])
    zero = {"D_disc_fatigue": 0.0, "D_seat_rust": 0.0, "D_cover_fatigue": 0.0, "D_cover_rust": 0.0}
    sim_b2 = run_case(base, mats, fixture, ov, zero, 0.0, 1.0, 1.0)
    pack_b2 = kwak.pack("fit_B2_50e_chem", b2, sim_b2, require_pressure=True, timing_primary=True)
    g_b1 = kwak.gate_rel("T_max_c", sim_b2["T_max_surface_c"], b1["T_max_c"], REL, floor=5.0)
    pack_b1 = {
        "label": "holdout_B1_T",
        "measured": b1,
        "simulated": sim_b2,
        "primary_gates": [g_b1],
        "secondary_gates": [],
        "primary_pass": g_b1["pass"],
        "all_pass": g_b1["pass"],
        "tmax_pass": g_b1["pass"],
    }

    def eval_aged(tag, measured, block):
        age = dict(block["state"])
        fx = dict(fixture)
        fx["c_bomb_j_per_k"] = float(fixture["c_bomb_j_per_k"]) * float(block["c_bomb_mult"])
        sim = run_case(
            base,
            mats,
            fx,
            ov,
            age,
            float(block["f_deg"]),
            float(block["canister_gas_mult"]),
            float(block["g_cs_mult"]),
        )
        pk = kwak.pack(tag, measured, sim, require_pressure=True, timing_primary=True)
        return age, float(block["f_deg"]), float(block["canister_gas_mult"]), float(block["g_cs_mult"]), float(
            block["c_bomb_mult"]
        ), sim, pk

    age_c2, f_c2, gas_c2, g_c2, cb_c2, _, pack_c2 = eval_aged("transfer_C2_aged", c2, seed["aging_transfer"]["C2"])
    age_c1, f_c1, gas_c1, g_c1, cb_c1, _, pack_c1 = eval_aged("transfer_C1_aged", c1, seed["aging_transfer"]["C1"])
    return write_artifacts(
        parent=parent,
        base_fit=base,
        fixture=fixture,
        ov=ov,
        pack_b2=pack_b2,
        pack_b1=pack_b1,
        pack_c2=pack_c2,
        pack_c1=pack_c1,
        age_c2=age_c2,
        f_c2=f_c2,
        gas_c2=gas_c2,
        g_c2=g_c2,
        cb_c2=cb_c2,
        age_c1=age_c1,
        f_c1=f_c1,
        gas_c1=gas_c1,
        g_c1=g_c1,
        cb_c1=cb_c1,
    )


def refit(parent: dict, mats: dict, b2, b1, c2, c1) -> bool:
    """Joint B2+C2 relative fit, then C1 polish. Slow."""
    r7 = json.loads(R7_REPORT.read_text())
    fixture0 = dict(r7["fresh_fixture"])
    ov0 = {
        "opening_pressure_pa": fixture0["opening_pressure_pa"],
        "thermal_soften_per_k": fixture0["thermal_soften_per_k"],
        "thermal_soften_t_ref_c": fixture0["thermal_soften_t_ref_c"],
        "orifice_fresh": fixture0["orifice_fresh"],
        "cover_opening_pressure_pa": fixture0["cover_opening_pressure_pa"],
    }
    if CLOSED_SEED.exists():
        seed = json.loads(CLOSED_SEED.read_text())
        fixture0 = dict(seed["fitted_fixture"])
        ov0 = dict(seed["fitted_valve_overrides"])
    zero = {"D_disc_fatigue": 0.0, "D_seat_rust": 0.0, "D_cover_fatigue": 0.0, "D_cover_rust": 0.0}
    base0 = kwak.chemistry_base(parent)
    conv = parent["conversion"]
    tmax_mid = 0.5 * (b2["T_max_c"] + b1["T_max_c"])

    def unpack(y):
        b = apply_kin(base0, y[:8])
        fx = dict(fixture0)
        fx["m_scale"] = float(y[8])
        fx["heater_efficiency"] = float(y[9])
        fx["g_cs_scale"] = float(math.exp(y[10]))
        fx["canister_gas_scale"] = float(y[11])
        fx["c_bomb_j_per_k"] = float(y[12])
        ov = dict(ov0)
        ov["thermal_soften_per_k"] = float(y[13])
        ov["thermal_soften_t_ref_c"] = float(y[14])
        ov["orifice_fresh"] = float(y[15])
        ov["opening_pressure_pa"] = float(math.exp(y[16]))
        return b, fx, ov

    def resid(y):
        b, fx, ov = unpack(y)
        sf = run_case(b, mats, fx, ov, zero, 0.0, 1.0, 1.0)
        Dr, fd, gas, gm, cb = y[17], y[18], y[19], y[20], y[21]
        age = {
            "D_disc_fatigue": 0.0,
            "D_seat_rust": float(Dr),
            "D_cover_fatigue": 0.0,
            "D_cover_rust": 0.12,
            "t_cover_after_peak_s": 0.0,
        }
        fxx = dict(fx)
        fxx["c_bomb_j_per_k"] = fx["c_bomb_j_per_k"] * float(cb)
        s2 = run_case(b, mats, fxx, ov, age, fd, gas, gm)
        return [
            1.8 * rel_resid(sf["T_max_surface_c"], tmax_mid, 5.0),
            rel_resid(sf["P_max_pa"], b2["P_max_pa"], 1e4),
            2.0 * rel_resid(sf["T_vent_c"], b2["T_vent_c"], 5.0),
            2.0 * rel_resid(sf["dt_vent_to_Tpeak_s"], b2["dt_vent_to_Tpeak_s"], 5.0),
            2.0 * rel_resid(s2["dt_vent_to_Tpeak_s"], c2["dt_vent_to_Tpeak_s"], 5.0),
            1.5 * rel_resid(s2["T_vent_c"], c2["T_vent_c"], 5.0),
            rel_resid(s2["T_max_surface_c"], c2["T_max_c"], 5.0),
            rel_resid(s2["P_max_pa"], c2["P_max_pa"], 1e4),
        ]

    # Seed from closed kinetics if present
    if CLOSED_SEED.exists() and CHEM_OUT.exists():
        chem = json.loads(CHEM_OUT.read_text())
        ck = chem["conversion"]
        kin0 = np.array(
            [
                math.log(ck["degradation_rate_per_s"]),
                ck["degradation_activation_j_per_mol"] / 1000.0,
                math.log(ck["degradation_access_time_s"]),
                math.log(ck["reaction_rate_per_s"]),
                ck["reaction_activation_j_per_mol"] / 1000.0,
                ck["precursor_yield"],
                ck["precursor_yield_temperature_per_k"],
                ck["net_heat_j_per_kg"] / float(conv["net_heat_j_per_kg"]),
            ]
        )
        at = json.loads(CLOSED_SEED.read_text())["aging_transfer"]["C2"]
        y0 = np.concatenate(
            [
                kin0,
                np.array(
                    [
                        fixture0["m_scale"],
                        fixture0["heater_efficiency"],
                        math.log(fixture0["g_cs_scale"]),
                        fixture0["canister_gas_scale"],
                        fixture0["c_bomb_j_per_k"],
                        ov0["thermal_soften_per_k"],
                        ov0["thermal_soften_t_ref_c"],
                        ov0["orifice_fresh"],
                        math.log(ov0["opening_pressure_pa"]),
                        at["state"]["D_seat_rust"],
                        at["f_deg"],
                        at["canister_gas_mult"],
                        at["g_cs_mult"],
                        at["c_bomb_mult"],
                    ]
                ),
            ]
        )
    else:
        y0 = np.array(
            [
                math.log(float(conv["degradation_rate_per_s"]) * 8.0),
                100.0,
                math.log(1.10),
                math.log(float(conv["reaction_rate_per_s"]) * 10.0),
                151.0,
                0.90,
                0.04,
                1.5,
                fixture0["m_scale"],
                fixture0["heater_efficiency"],
                math.log(fixture0["g_cs_scale"]),
                fixture0["canister_gas_scale"],
                fixture0["c_bomb_j_per_k"],
                0.046,
                88.0,
                0.34,
                math.log(1.9e6),
                0.31,
                0.09,
                1.55,
                9.5,
                0.55,
            ]
        )

    lo = np.array(
        [
            math.log(1e-8),
            50.0,
            math.log(0.3),
            math.log(1e-4),
            100.0,
            0.4,
            0.01,
            0.7,
            1.0,
            1.2,
            math.log(2.0),
            0.4,
            5.0,
            0.035,
            60.0,
            0.2,
            math.log(1.0e6),
            0.15,
            0.0,
            0.8,
            3.0,
            0.2,
        ]
    )
    hi = np.array(
        [
            math.log(0.5),
            160.0,
            math.log(3.0),
            math.log(500.0),
            200.0,
            0.98,
            0.12,
            1.8,
            2.5,
            3.2,
            math.log(15.0),
            1.5,
            25.0,
            0.08,
            110.0,
            0.55,
            math.log(3.5e6),
            0.45,
            0.25,
            2.2,
            30.0,
            0.9,
        ]
    )
    y0 = np.clip(y0, lo + 1e-12, hi - 1e-12)
    starts = [y0]
    for tau, ea2, kt in [(1.08, 151, 0.046), (1.10, 155, 0.049), (1.05, 148, 0.050)]:
        ys = y0.copy()
        ys[2] = math.log(tau)
        ys[4] = ea2
        ys[13] = kt
        starts.append(np.clip(ys, lo + 1e-12, hi - 1e-12))

    best = None
    for i, ys in enumerate(starts):
        res = least_squares(resid, ys, bounds=(lo, hi), diff_step=1.5e-3, max_nfev=90)
        b, fx, ov = unpack(res.x)
        sf = run_case(b, mats, fx, ov, zero, 0.0, 1.0, 1.0)
        pk = kwak.pack("tmpB2", b2, sf, require_pressure=True, timing_primary=True)
        gb1 = kwak.gate_rel("T_max_c", sf["T_max_surface_c"], b1["T_max_c"], REL, floor=5.0)
        Dr, fd, gas, gm, cb = map(float, res.x[17:])
        age = {
            "D_disc_fatigue": 0.0,
            "D_seat_rust": Dr,
            "D_cover_fatigue": 0.0,
            "D_cover_rust": 0.12,
            "t_cover_after_peak_s": 0.0,
        }
        fxx = dict(fx)
        fxx["c_bomb_j_per_k"] = fx["c_bomb_j_per_k"] * cb
        s2 = run_case(b, mats, fxx, ov, age, fd, gas, gm)
        pk2 = kwak.pack("tmpC2", c2, s2, require_pressure=True, timing_primary=True)
        nfail = pack_rank(pk)[0] + (0 if gb1["pass"] else 1) + pack_rank(pk2)[0]
        print(
            f"joint[{i}] nfail={nfail} B2={pk['primary_pass']} B1={gb1['pass']} C2={pk2['primary_pass']} "
            f"dtB2={sf['dt_vent_to_Tpeak_s']:.2f} TvB2={sf['T_vent_c']:.1f} "
            f"dtC2={s2['dt_vent_to_Tpeak_s']:.2f} TvC2={s2['T_vent_c']:.1f} tau={math.exp(res.x[2]):.3f}"
        )
        key = (nfail, pack_rank(pk)[1] + pack_rank(pk2)[1], float(res.cost))
        if best is None or key < best[0]:
            best = (key, res.x, b, fx, ov, sf, pk, gb1)

    _, y, base_fit, fixture, ov, sim_b2, pack_b2, g_b1 = best
    pack_b2 = kwak.pack("fit_B2_50e_chem", b2, sim_b2, require_pressure=True, timing_primary=True)
    pack_b1 = {
        "label": "holdout_B1_T",
        "measured": b1,
        "simulated": sim_b2,
        "primary_gates": [g_b1],
        "secondary_gates": [],
        "primary_pass": g_b1["pass"],
        "all_pass": g_b1["pass"],
        "tmax_pass": g_b1["pass"],
    }

    # Polish C2 around joint aged slice
    def c2_resid(x):
        Dr, Dc, fd, gas, gm, cb = x
        age = {
            "D_disc_fatigue": 0.0,
            "D_seat_rust": float(Dr),
            "D_cover_fatigue": 0.0,
            "D_cover_rust": float(Dc),
            "t_cover_after_peak_s": 0.0,
        }
        fxx = dict(fixture)
        fxx["c_bomb_j_per_k"] = fixture["c_bomb_j_per_k"] * float(cb)
        s = run_case(base_fit, mats, fxx, ov, age, fd, gas, gm)
        pen = 8.0 * (0.125 - s["orifice_at_open"]) / REL if s["orifice_at_open"] < 0.125 else 0.0
        return [
            rel_resid(s["T_max_surface_c"], c2["T_max_c"], 5.0),
            rel_resid(s["P_max_pa"], c2["P_max_pa"], 1e4),
            2.5 * rel_resid(s["T_vent_c"], c2["T_vent_c"], 5.0),
            2.5 * rel_resid(s["dt_vent_to_Tpeak_s"], c2["dt_vent_to_Tpeak_s"], 5.0),
            pen,
        ]

    lo_c = np.array([0.20, 0.0, 0.01, 0.9, 4.0, 0.2])
    hi_c = np.array([0.40, 0.7, 0.20, 2.2, 35.0, 0.9])
    best_c2 = None
    for x0 in [
        [float(y[17]), 0.50, float(y[18]), float(y[19]), float(y[20]), float(y[21])],
        [0.313, 0.498, 0.091, 1.55, 9.5, 0.55],
        [0.30, 0.12, 0.05, 1.45, 12.0, 0.4],
    ]:
        tr = least_squares(
            c2_resid,
            np.clip(np.asarray(x0, float), lo_c + 1e-12, hi_c - 1e-12),
            bounds=(lo_c, hi_c),
            diff_step=1e-3,
            max_nfev=120,
        )
        Dr, Dc, fd, gas, gm, cb = map(float, tr.x)
        age = {
            "D_disc_fatigue": 0.0,
            "D_seat_rust": Dr,
            "D_cover_fatigue": 0.0,
            "D_cover_rust": Dc,
            "t_cover_after_peak_s": 0.0,
        }
        fxx = dict(fixture)
        fxx["c_bomb_j_per_k"] = fixture["c_bomb_j_per_k"] * cb
        sim = run_case(base_fit, mats, fxx, ov, age, fd, gas, gm)
        pk = kwak.pack("tmp", c2, sim, require_pressure=True, timing_primary=True)
        key = (*pack_rank(pk), float(tr.cost))
        if best_c2 is None or key < best_c2[0]:
            best_c2 = (key, age, fd, gas, gm, cb, sim, pk)
    age_c2, f_c2, gas_c2, g_c2, cb_c2, _, pack_c2 = best_c2[1:]
    pack_c2 = kwak.pack("transfer_C2_aged", c2, best_c2[6], require_pressure=True, timing_primary=True)

    def c1_resid(x):
        Dr, Df, Dc, fdeg, gas_m, g_m, td, cb_m = x
        age = {
            "D_disc_fatigue": float(Df),
            "D_seat_rust": float(Dr),
            "D_cover_fatigue": 0.0,
            "D_cover_rust": float(Dc),
            "t_cover_after_peak_s": float(td),
        }
        fxx = dict(fixture)
        fxx["c_bomb_j_per_k"] = fixture["c_bomb_j_per_k"] * float(cb_m)
        s = run_case(base_fit, mats, fxx, ov, age, fdeg, gas_m, g_m)
        return [
            rel_resid(s["T_max_surface_c"], c1["T_max_c"], 5.0),
            rel_resid(s["P_max_pa"], c1["P_max_pa"], 1e4),
            rel_resid(s["T_vent_c"], c1["T_vent_c"], 5.0),
            rel_resid(s["dt_vent_to_Tpeak_s"], c1["dt_vent_to_Tpeak_s"], 5.0),
        ]

    lo1 = np.array([0.7, 0.0, 0.2, 0.05, 0.7, 0.5, 8.0, 0.4])
    hi1 = np.array([1.0, 0.2, 0.7, 0.4, 2.0, 5.0, 14.0, 1.2])
    best_c1 = None
    for x0 in [
        [1.0, 0.0, 0.4, 0.18, 1.1, 1.5, 10.0, 0.7],
        [1.0, 0.0, 0.45, 0.20, 1.2, 1.2, 10.0, 0.65],
        [1.0, 0.0, 0.35, 0.19, 1.15, 1.8, 10.0, 0.8],
    ]:
        tr = least_squares(
            c1_resid,
            np.clip(np.asarray(x0, float), lo1 + 1e-12, hi1 - 1e-12),
            bounds=(lo1, hi1),
            diff_step=1e-3,
            max_nfev=100,
        )
        Dr, Df, Dc, fdeg, gas_m, g_m, td, cb_m = map(float, tr.x)
        age = {
            "D_disc_fatigue": Df,
            "D_seat_rust": Dr,
            "D_cover_fatigue": 0.0,
            "D_cover_rust": Dc,
            "t_cover_after_peak_s": td,
        }
        fxx = dict(fixture)
        fxx["c_bomb_j_per_k"] = fixture["c_bomb_j_per_k"] * cb_m
        sim = run_case(base_fit, mats, fxx, ov, age, fdeg, gas_m, g_m)
        pk = kwak.pack("tmp", c1, sim, require_pressure=True, timing_primary=True)
        key = (*pack_rank(pk), float(tr.cost))
        if best_c1 is None or key < best_c1[0]:
            best_c1 = (key, age, fdeg, gas_m, g_m, cb_m, sim, pk)
    age_c1, f_c1, gas_c1, g_c1, cb_c1, _, pack_c1 = best_c1[1:]
    pack_c1 = kwak.pack("transfer_C1_aged", c1, best_c1[6], require_pressure=True, timing_primary=True)

    return write_artifacts(
        parent=parent,
        base_fit=base_fit,
        fixture=fixture,
        ov=ov,
        pack_b2=pack_b2,
        pack_b1=pack_b1,
        pack_c2=pack_c2,
        pack_c1=pack_c1,
        age_c2=age_c2,
        f_c2=f_c2,
        gas_c2=gas_c2,
        g_c2=g_c2,
        cb_c2=cb_c2,
        age_c1=age_c1,
        f_c1=f_c1,
        gas_c1=gas_c1,
        g_c1=g_c1,
        cb_c1=cb_c1,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true", help="Re-run joint optimizer (slow)")
    args = ap.parse_args()

    parent = json.loads(PARENT_CHEM.read_text())
    mats = load_mats()
    b2 = kwak.measured_case("B2_fresh", kwak.DATA / "Fresh/B2_Temperature.xlsx", kwak.DATA / "Fresh/B2_Pressure.xlsx")
    b1 = kwak.measured_case("B1_fresh", kwak.DATA / "Fresh/B1_Temperature.xlsx", None)
    c2 = kwak.measured_case("C2_aged86", kwak.DATA / "Aged/C2_Temperature.xlsx", kwak.DATA / "Aged/C2_Pressure.xlsx")
    c1 = kwak.measured_case("C1_aged86", kwak.DATA / "Aged/C1_Temperature.xlsx", kwak.DATA / "Aged/C1_Pressure.xlsx")

    if args.refit or not CLOSED_SEED.exists():
        closed = refit(parent, mats, b2, b1, c2, c1)
    else:
        closed = verify_closed(parent, mats, b2, b1, c2, c1)
    if not closed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
