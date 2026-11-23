#!/usr/bin/env python3
"""Kwak canister TR with multi-mode valve/cover material aging — r7.

Materials (separate aging modes/functions):
  - cid-vent-disc: thermal soften + fatigue_creep → earlier open
  - valve-seat: rust_fouling → stiffer p_open / clogged orifice
  - top-cover-crimp: own fatigue/rust on harder cover threshold

Chemistry: frozen HG2 R1→φ→R2 (no prefactor×88, no post-valve rate hack).
Aged contents inventory: optional R1 pre-conversion at φ(25°C)→mostly Res.

Fresh fit (D=0) → freeze fixture → aged states fit D_rust/D_fatigue (+f_deg).
Does not touch module-4x4 / FSRI059.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_hg2_runaway_chemistry import R_GAS

OUT = ROOT / "data/calibration/kwak-canister-tr-transfer-20261123-r7"
REGISTRY = ROOT / "data/model-registry/reports/kwak-canister-tr-transfer-20261123-r7.json"
CHEM = ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
MATERIALS = ROOT / "examples/battery-models/materials/cylindrical-safety-aging-materials-v1.json"
FSRI_BATTERY = ROOT / "examples/contracts/batteries/fsri30-18650-selfheat059.json"
DATA = ROOT / "data/experiments/kwak-tr-osf-c2hnq-2026/raw/Dataset_TR/Cell/NMC 2170"

V_CANISTER_M3 = 0.002829
HEATER_RATE_K_PER_S = 5.5 / 60.0
R_OUT_21700 = 0.0105
H_OUT_21700 = 0.070
T_SHELL = 0.0002
P_FILE_TO_PA = 1.0e5
# After chemistry is spent: kill heater and wait for surface rollover.
# Old THERMAL_RELAX_S=90 pinned t_peak≈chem_done+90 and faked dt≈90 s.
POST_CHEM_MAX_S = 180.0
POST_CHEM_COOL_K = 8.0
POST_CHEM_COOL_HOLD_S = 2.0
P_OPEN_CEIL_PA = 2.5e7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_series(path: Path) -> np.ndarray:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    wb.close()
    a = []
    for r in rows:
        if r and r[0] is not None and r[1] is not None:
            try:
                a.append((float(r[0]), float(r[1])))
            except (TypeError, ValueError):
                continue
    return np.asarray(a, float)


def measured_case(tag: str, t_path: Path, p_path: Path | None) -> dict:
    T = load_series(t_path)
    t, y = T[:, 0], T[:, 1]
    im = int(np.argmax(y))
    out = {
        "tag": tag,
        "T_path": str(t_path.relative_to(ROOT)),
        "T_path_sha256": sha256_file(t_path),
        "T_max_c": float(y[im]),
        "t_peak_s": float(t[im]),
        "T_end_c": float(y[-1]),
        "peak_qualified": bool(im < len(y) - 10 and y[-1] < 0.9 * y[im]),
        "has_pressure": False,
    }
    if p_path is None or not p_path.exists():
        return out
    P = load_series(p_path)
    tp, p = P[:, 0], P[:, 1]
    dPdt = np.diff(p) / np.maximum(np.diff(tp), 1e-9)
    iv = int(np.argmax(dPdt)) + 1
    ip = int(np.argmax(p))
    t_vent = float(tp[iv])
    out.update(
        {
            "has_pressure": True,
            "P_path": str(p_path.relative_to(ROOT)),
            "P_path_sha256": sha256_file(p_path),
            "t_vent_s": t_vent,
            "P_vent_file": float(p[iv]),
            "P_max_file": float(p[ip]),
            "P_max_pa": float(p[ip]) * P_FILE_TO_PA,
            "t_Pmax_s": float(tp[ip]),
            "T_vent_c": float(np.interp(t_vent, t, y)),
            "dt_vent_to_Tpeak_s": float(t[im] - t_vent),
            "pressure_unit_assumption": "bar_gauge_file * 1e5 → Pa",
        }
    )
    return out


def load_materials() -> dict:
    cat = json.loads(MATERIALS.read_text())
    by_role = {m["role"]: m for m in cat["materials"]}
    return {"catalog": cat, "by_role": by_role}


def chemistry_base(chem: dict) -> dict:
    conv = chem["conversion"]
    bat = json.loads(FSRI_BATTERY.read_text())
    h_contact = float(bat["shell"]["contents_contact_h"])
    a_lat = 2.0 * math.pi * R_OUT_21700 * H_OUT_21700
    r_in = R_OUT_21700 - T_SHELL
    h_in = H_OUT_21700 - 2.0 * T_SHELL
    v_contents = math.pi * r_in * r_in * h_in
    v_outer = math.pi * R_OUT_21700 * R_OUT_21700 * H_OUT_21700
    m_shell = (v_outer - v_contents) * 7800.0
    m_react = float(conv["mass_kg"])
    m_vol = float(conv["volatile_phase"]["initial_mass_kg"])
    return {
        "m_react0": m_react,
        "m_vol0": m_vol,
        "c_contents0": 63.67965269007142,
        "c_shell0": m_shell * 500.0,
        "g_cs0": h_contact * a_lat,
        "v_pore_free0": max(1e-7, v_contents - m_react / 2300.0 - m_vol / 1200.0),
        "q_int": float(conv["net_heat_j_per_kg"]),
        "f_gas": float(conv["gas_chemical_fraction"]),
        "y_max": float(conv["gas_yield_max"]),
        "t_gas_ref": float(conv["gas_yield_reference_k"]),
        "b_gas": float(conv["gas_yield_temperature_per_k"]),
        "phi_ref": float(conv["precursor_yield"]),
        "t_phi_ref": float(conv["precursor_temperature_ref_k"]),
        "b_phi": float(conv["precursor_yield_temperature_per_k"]),
        "price": float(conv["full_charge_energy_j"]) / m_react,
        "p_kin": [
            math.log(float(conv["degradation_rate_per_s"])),
            float(conv["degradation_activation_j_per_mol"]) / 1000.0,
            math.log(float(conv["degradation_access_time_s"])),
            math.log(float(conv["reaction_rate_per_s"])),
            float(conv["reaction_activation_j_per_mol"]) / 1000.0,
        ],
    }


def effective_mechanics(mats: dict, *, Tc: float, state: dict, fresh_overrides: dict) -> dict:
    """Compose p_open / orifice / cover from materials × aging state.

    Disc: thermal soften × fatigue soften.
    Seat rust: blend disc path toward seize_pressure (not × on softened foil).
    Cover: independent structural threshold (may open if valve is seized).
    """
    disc = mats["by_role"]["cid_vent_disc"]
    seat = mats["by_role"]["valve_seat"]
    cover = mats["by_role"]["top_cover_crimp"]

    p_ref = float(fresh_overrides.get("opening_pressure_pa", disc["fresh"]["opening_pressure_pa"]))
    p_floor = float(disc["fresh"]["p_floor_pa"])
    k_t = float(fresh_overrides.get("thermal_soften_per_k", disc["fresh"]["thermal_soften_per_k"]))
    t_ref_c = float(fresh_overrides.get("thermal_soften_t_ref_c", disc["fresh"]["thermal_soften_t_ref_c"]))
    orifice0 = float(fresh_overrides.get("orifice_fresh", disc["fresh"]["orifice_fresh"]))
    p_cover0 = float(fresh_overrides.get("cover_opening_pressure_pa", cover["fresh"]["opening_pressure_pa"]))

    D_fat = float(state.get("D_disc_fatigue", 0.0))
    D_rust = float(state.get("D_seat_rust", 0.0))
    D_c_fat = float(state.get("D_cover_fatigue", 0.0))
    D_c_rust = float(state.get("D_cover_rust", 0.0))

    a_fat = float(disc["aging_modes"]["fatigue_creep"]["alpha"])
    rust = seat["aging_modes"]["rust_fouling"]
    kappa = float(rust.get("kappa", 2.2))
    p_seize = float(rust.get("seize_pressure_pa", 4.5e6))
    g_rust = float(rust["gamma"])
    orifice_floor = float(rust["orifice_floor"])
    a_c = float(cover["aging_modes"]["fatigue_creep"]["alpha"])
    b_c = float(cover["aging_modes"]["rust_fouling"]["beta"])

    p_thermal = max(p_floor, p_ref * math.exp(-k_t * max(0.0, Tc - (273.15 + t_ref_c))))
    p_disc = p_thermal * max(0.05, 1.0 - a_fat * D_fat)
    w = 1.0 - math.exp(-kappa * max(0.0, D_rust))
    p_valve = (1.0 - w) * p_disc + w * p_seize
    p_valve = min(P_OPEN_CEIL_PA, max(p_floor, p_valve))
    # Clog: exponential in D so high rust can nearly seal (floor only).
    orifice = max(orifice_floor, orifice0 * math.exp(-g_rust * D_rust * 3.0))
    orifice = min(1.0, orifice)
    p_cover = p_cover0 * max(0.2, 1.0 - a_c * D_c_fat) * (1.0 + b_c * D_c_rust)
    # Cover above valve, but not unreachable: clogged cells can still get a late
    # head dump when gauge climbs past cover (needed for post-peak dP/dt / C1).
    p_cover = max(p_valve * 1.08, p_cover, 1.05 * p_floor) * (1.0 + 0.35 * w)
    p_cover = min(P_OPEN_CEIL_PA, p_cover)
    return {"p_valve_pa": p_valve, "orifice": orifice, "p_cover_pa": p_cover, "rust_w": w}


def simulate_canister(
    base: dict,
    mats: dict,
    *,
    soc: float,
    t_start_c: float,
    m_scale: float,
    heater_eff: float,
    g_scale: float,
    canister_gas_scale: float,
    c_bomb: float,
    fresh_overrides: dict,
    aging_state: dict,
    f_deg: float = 0.0,
) -> dict:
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

    m_react = base["m_react0"] * m_scale
    m_vol = base["m_vol0"] * m_scale
    c_c = base["c_contents0"] * m_scale
    c_s = base["c_shell0"] + c_bomb
    g_cs = base["g_cs0"] * g_scale
    v_pore = max(1e-7, base["v_pore_free0"] * m_scale)
    q_int = base["q_int"]
    f_gas = base["f_gas"]
    y_max = base["y_max"]
    t_gas_ref = base["t_gas_ref"]
    b_gas = base["b_gas"]
    phi_ref = base["phi_ref"]
    t_phi_ref = base["t_phi_ref"]
    b_phi = base["b_phi"]
    price = base["price"]

    # Aged electrical inventory via R1 at ~25°C (mostly inert Res).
    f_deg = min(0.95, max(0.0, f_deg))
    phi25 = min(1.0, max(0.0, phi_ref * math.exp(min(80.0, max(-80.0, b_phi * ((273.15 + 25.0) - t_phi_ref))))))
    degraded = f_deg * m_react
    Bd = phi25 * degraded
    Res = (1.0 - phi25) * degraded
    Bc = m_react * soc * (1.0 - f_deg)
    A = m_react * (1.0 - soc) * (1.0 - f_deg)
    # renormalize if soc=1
    if soc >= 0.999:
        A = 0.0
        Bc = m_react - degraded

    Tc = 273.15 + t_start_c
    Ts = 273.15 + t_start_c
    E_acc = 0.0
    evap_done = 0.0
    r2_gas_cum = 0.0
    m_can = 0.0
    valve = False
    cover = False
    t_mech_open = None
    T_mech_open_c = None
    T_cover_c = None
    t_cover = None
    p_valve_at_open = None
    p_cover_at_open = None
    orifice_at_open = None
    t = 0.0
    T_peak_s = Ts
    T_peak_c = Tc
    t_peak = 0.0
    P_max = 0.0
    chem_done_t = None
    cool_hold_s = 0.0
    m_air0 = 101325.0 * v_pore / (287.0 * 298.15)
    q_heater_on = heater_eff * HEATER_RATE_K_PER_S * (c_c + c_s)
    # Sparse canister history for max-dP/dt vent marker (matches Kwak file definition).
    hist_t: list[float] = []
    hist_P: list[float] = []
    hist_Ts: list[float] = []
    t_hist_last = -1e9

    for _ in range(1800000):
        mech = effective_mechanics(mats, Tc=Tc, state=aging_state, fresh_overrides=fresh_overrides)
        open_frac = 1.0 if cover else (mech["orifice"] if valve else 0.0)

        r_arr = k1_ref * math.exp(min(80.0, max(-80.0, ea1 / R_GAS * (1.0 / 390.15 - 1.0 / Tc))))
        r1 = r_arr / (1.0 + tau1 * r_arr) if tau1 > 0 else r_arr
        k2 = k2_ref * math.exp(min(80.0, max(-80.0, ea2 / R_GAS * (1.0 / 463.15 - 1.0 / Tc))))
        phi = min(1.0, max(0.0, phi_ref * math.exp(min(80.0, max(-80.0, b_phi * (Tc - t_phi_ref))))))
        y_eff = min(y_max, y_max * math.exp(min(80.0, max(-80.0, b_gas * (Tc - t_gas_ref)))))

        c_cell = max(1.0, c_c - m_react * 900.0 + (A + Bc + Bd) * 900.0 + Res * 800.0 - evap_done * 1800.0)
        alive = (A + Bc + Bd) > 1e-4 * m_react
        q_heater = 0.0 if chem_done_t is not None else q_heater_on
        p_chem_est = k2 * (Bd * q_int + E_acc) * (1.0 - f_gas) if alive else 0.0
        dTc_est = abs(p_chem_est / c_cell) + abs(g_cs * (Tc - Ts) / c_cell) + abs(q_heater / c_cell)
        rate_term = (r1 * (A + Bc) / m_react + k2 * Bd / m_react) if alive else 1e-12
        dt = min(0.5, 0.08 / max(dTc_est, 1e-5), 0.006 / max(rate_term, 1e-12))
        dt = max(4e-4, dt)

        p_sat = 101325.0 * math.exp(500000.0 / 287.0 * (1.0 / 400.0 - 1.0 / Tc))
        gauge = (m_air0 + r2_gas_cum) * 287.0 * Tc / v_pore + p_sat - 101325.0
        blowdown = 0.0
        if not valve and gauge >= mech["p_valve_pa"]:
            valve = True
            p_valve_at_open = mech["p_valve_pa"]
            orifice_at_open = mech["orifice"]
            if t_mech_open is None:
                T_mech_open_c = Ts - 273.15
                t_mech_open = t
            # Initial blowdown ∝ orifice (fresh sharp canister dP/dt; clogged weak).
            m_pore = m_air0 + r2_gas_cum
            frac = min(0.95, max(0.0, mech["orifice"])) * gauge / max(gauge + 101325.0, 1.0)
            blowdown = frac * m_pore
            r2_gas_cum = max(0.0, r2_gas_cum - blowdown)
        # Cover: unsealed if valve never opened. Clogged path: thermal/pressure head
        # dump a controlled delay after surface peak (Aged C1 has max dP/dt on cooldown).
        prior_orf = 0.0 if orifice_at_open is None else float(orifice_at_open)
        clogged = valve and prior_orf < 0.08
        t_delay = float(aging_state.get("t_cover_after_peak_s", 0.0))
        post_peak_dump = (
            clogged
            and t_delay > 0.0
            and chem_done_t is not None
            and t_peak > 0.0
            and (t - t_peak) >= t_delay
        )
        allow_cover = (not valve and gauge >= mech["p_cover_pa"]) or post_peak_dump
        if not cover and allow_cover:
            cover = True
            T_cover_c = Ts - 273.15
            t_cover = t
            p_cover_at_open = mech["p_cover_pa"]
            if t_mech_open is None:
                T_mech_open_c = Ts - 273.15
                t_mech_open = t
                orifice_at_open = 1.0
            m_pore = m_air0 + r2_gas_cum
            frac = 0.95 * gauge / max(gauge + 101325.0, 1.0) if m_pore > 0 else 0.0
            # Even if pore gauge is low, eject remaining inventory fraction on head dump.
            frac = max(frac, 0.5 if post_peak_dump else 0.0)
            blowdown += min(m_pore, frac * m_pore + (0.002 if post_peak_dump else 0.0))
            r2_gas_cum = max(0.0, r2_gas_cum - blowdown)

        if alive:
            healthy = A + Bc
            new_c = Bc * math.exp(-r1 * dt)
            r1_c = max(0.0, Bc - new_c)
            degraded_step = healthy * (-math.expm1(-r1 * dt))
            inert = (1.0 - phi) * degraded_step
            diff = abs(r1 - k2)
            feed = math.exp(-min(r1, k2) * dt) * (-math.expm1(-diff * dt) / diff if diff > 1e-12 else dt)
            decay = math.exp(-k2 * dt)
            new_bd = Bd * decay + phi * r1 * healthy * feed
            reacted = max(0.0, Bd + phi * degraded_step - new_bd)
            new_acc = E_acc * decay + price * phi * r1 * Bc * feed
            extra_rel = max(0.0, E_acc + price * phi * r1_c - new_acc)
            released = q_int * reacted + extra_rel
            solid_heat = (1.0 - f_gas) * released
            gen_gas = y_eff * reacted
            r2_gas_cum += gen_gas
            A *= math.exp(-r1 * dt)
            Bc = new_c
            Bd = new_bd
            Res += inert + (1.0 - y_eff) * reacted
            E_acc = new_acc
        else:
            solid_heat = 0.0
            gen_gas = 0.0
            if chem_done_t is None:
                chem_done_t = t

        if cover:
            target_evap = m_vol * (1.0 / (1.0 + math.exp(-(Tc - 442.0) / 8.0)))
        elif valve:
            of = open_frac
            target_evap = min(
                m_vol,
                of * m_vol * (1.0 / (1.0 + math.exp(-(Tc - 420.0) / 12.0)))
                + (1.0 - of) * min(m_vol, p_sat * v_pore / (287.0 * Tc)),
            )
        else:
            target_evap = min(m_vol, p_sat * v_pore / (287.0 * Tc))
        de_evap = max(0.0, target_evap - evap_done)
        evap_done += de_evap
        # Recompute open_frac after possible open this step.
        open_frac = 1.0 if cover else (mech["orifice"] if valve else 0.0)
        # Orifice-limited bleed of stored pore inventory (not only newly generated gas).
        bleed = 0.0
        if open_frac > 0.0:
            m_pore = m_air0 + r2_gas_cum
            gauge_now = m_pore * 287.0 * Tc / v_pore + p_sat - 101325.0
            if gauge_now > 0.0 and m_pore > 0.0:
                # ~orifice * overpressure time-constant ~0.25 s at orifice=1.
                bleed = open_frac * m_pore * min(1.0, dt / 0.08) * min(1.0, gauge_now / 2.0e5)
                bleed = min(bleed, 0.9 * m_pore)
                r2_gas_cum = max(0.0, r2_gas_cum - bleed)
        m_can += canister_gas_scale * (blowdown + bleed + open_frac * (gen_gas + de_evap))
        net_heat = solid_heat - de_evap * 500000.0 - gen_gas * 1000.0 * (Tc - 300.0)

        q_cs = g_cs * (Tc - Ts)
        Tc = Tc + (net_heat - q_cs * dt) / c_cell
        Ts = Ts + (q_cs * dt + q_heater * dt) / max(c_s, 1.0)
        t += dt

        if Ts > T_peak_s:
            T_peak_s = Ts
            t_peak = t
        if Tc > T_peak_c:
            T_peak_c = Tc
        P_gauge = 0.0
        if m_can > 0:
            P_abs = m_can * 287.0 * max(Ts, 300.0) / V_CANISTER_M3
            P_gauge = max(0.0, P_abs - 101325.0)
            P_max = max(P_max, P_gauge)
        # Sample canister P; always capture blowdown steps for max-dP/dt.
        if blowdown > 0.0 or t - t_hist_last >= 0.5 or (open_frac > 0 and t - t_hist_last >= 0.1):
            hist_t.append(t)
            hist_P.append(P_gauge)
            hist_Ts.append(Ts)
            t_hist_last = t

        if chem_done_t is not None:
            if Ts < T_peak_s - POST_CHEM_COOL_K:
                cool_hold_s += dt
            else:
                cool_hold_s = 0.0
            if cool_hold_s >= POST_CHEM_COOL_HOLD_S:
                break
            if (t - chem_done_t) > POST_CHEM_MAX_S:
                break
        if t > 8000.0:
            break

    # Vent marker aligned to Kwak max-dP/dt, with free-vent vs clogged split:
    # large orifice → initial blowdown dominates (use mechanical open, as in Fresh B2);
    # clogged/seized → chem-pulse dP/dt dominates (use argmax dP/dt, as in Aged C1).
    T_vent_c = None
    t_vent = None
    t_dp = None
    T_dp = None
    if len(hist_t) >= 3:
        best_i = 1
        best_dp = -1.0
        for i in range(1, len(hist_t)):
            dt_h = max(1e-9, hist_t[i] - hist_t[i - 1])
            dp = (hist_P[i] - hist_P[i - 1]) / dt_h
            if dp > best_dp:
                best_dp = dp
                best_i = i
        if best_dp > 0.0 and hist_P[best_i] > 1000.0:
            t_dp = hist_t[best_i]
            T_dp = hist_Ts[best_i] - 273.15
    orf = 0.0 if orifice_at_open is None else float(orifice_at_open)
    if orf >= 0.12 and t_mech_open is not None:
        t_vent = t_mech_open
        T_vent_c = T_mech_open_c
    elif t_dp is not None:
        t_vent = t_dp
        T_vent_c = T_dp
    elif t_mech_open is not None:
        t_vent = t_mech_open
        T_vent_c = T_mech_open_c

    return {
        "T_vent_c": T_vent_c if T_vent_c is not None else 999.0,
        "t_vent_s": t_vent if t_vent is not None else 9999.0,
        "T_mech_open_c": T_mech_open_c if T_mech_open_c is not None else 999.0,
        "t_mech_open_s": t_mech_open if t_mech_open is not None else 9999.0,
        "T_cover_c": T_cover_c if T_cover_c is not None else 999.0,
        "t_cover_s": t_cover if t_cover is not None else 9999.0,
        "dt_valve_to_cover_s": (t_cover - t_mech_open) if (t_cover is not None and t_mech_open is not None) else 9999.0,
        "p_valve_at_open_pa": p_valve_at_open if p_valve_at_open is not None else 999.0,
        "p_cover_at_open_pa": p_cover_at_open if p_cover_at_open is not None else 999.0,
        "orifice_at_open": orifice_at_open if orifice_at_open is not None else 999.0,
        "T_max_surface_c": T_peak_s - 273.15,
        "T_max_contents_c": T_peak_c - 273.15,
        "t_peak_s": t_peak,
        "dt_vent_to_Tpeak_s": (t_peak - t_vent) if t_vent is not None else 9999.0,
        "P_max_pa": P_max,
        "P_max_file_bar": P_max / P_FILE_TO_PA,
        "m_can_kg": m_can,
        "valve_opened": valve,
        "cover_opened": cover,
        "aging_state": dict(aging_state),
        "f_deg": f_deg,
    }


# Timing: relative error ≤3% (target ≤2%). Absolute soft tols are forbidden.
DT_REL_TOL = 0.03
DT_REL_TARGET = 0.02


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


def gate_rel(name, value, target, rel_tol, *, floor: float = 1.0):
    """Relative gate |v-t|/max(|t|,floor) ≤ rel_tol. floor avoids /0 for tiny targets."""
    scale = max(abs(float(target)), float(floor))
    rel = abs(float(value) - float(target)) / scale
    return {
        "name": name,
        "value": float(value),
        "target": float(target),
        "tol_rel": float(rel_tol),
        "floor_s": float(floor),
        "abs_error": abs(float(value) - float(target)),
        "rel_error": rel,
        "pass": rel <= float(rel_tol),
    }


def pack(label, measured, sim, *, require_pressure: bool, timing_primary: bool = False):
    # Temperatures: 3% relative (floor 5 °C). Pressure: 3% relative (floor 10 kPa).
    primary = [gate_rel("T_max_c", sim["T_max_surface_c"], measured["T_max_c"], DT_REL_TOL, floor=5.0)]
    secondary = []
    if require_pressure and measured.get("has_pressure"):
        primary.extend(
            [
                gate_rel("P_max_pa", sim["P_max_pa"], measured["P_max_pa"], DT_REL_TOL, floor=1.0e4),
                gate_rel("T_vent_c", sim["T_vent_c"], measured["T_vent_c"], DT_REL_TOL, floor=5.0),
            ]
        )
        meas_dt = float(measured["dt_vent_to_Tpeak_s"])
        sim_dt = float(sim["dt_vent_to_Tpeak_s"])
        # Near-coincident experiments (|dt| small): compare signed dt with floor=5 s
        # so 2–3% is meaningful; sign must match direction of peak vs vent.
        g_dt = gate_rel("dt_vent_to_Tpeak_s", sim_dt, meas_dt, DT_REL_TOL, floor=5.0)
        g_dt["note"] = f"relative ≤{DT_REL_TOL:.0%} (target ≤{DT_REL_TARGET:.0%}); floor=5 s"
        if timing_primary:
            primary.append(g_dt)
        else:
            secondary.append(g_dt)
    return {
        "label": label,
        "measured": measured,
        "simulated": sim,
        "primary_gates": primary,
        "secondary_gates": secondary,
        "primary_pass": all(g["pass"] for g in primary),
        "all_pass": all(g["pass"] for g in primary + secondary),
        "tmax_pass": primary[0]["pass"],
    }


def main() -> None:
    chem = json.loads(CHEM.read_text())
    base = chemistry_base(chem)
    mats = load_materials()
    b2 = measured_case("B2_fresh", DATA / "Fresh/B2_Temperature.xlsx", DATA / "Fresh/B2_Pressure.xlsx")
    b1 = measured_case("B1_fresh", DATA / "Fresh/B1_Temperature.xlsx", None)
    c1 = measured_case("C1_aged86", DATA / "Aged/C1_Temperature.xlsx", DATA / "Aged/C1_Pressure.xlsx")
    c2 = measured_case("C2_aged86", DATA / "Aged/C2_Temperature.xlsx", DATA / "Aged/C2_Pressure.xlsx")
    t0 = 40.0
    zero_age = {"D_disc_fatigue": 0.0, "D_seat_rust": 0.0, "D_cover_fatigue": 0.0, "D_cover_rust": 0.0}

    # --- Fresh fixture fit (D=0), frozen HG2 chemistry ---
    def fresh_residuals(x):
        m_scale, k_t, t_ref, log_cover, orifice, heater, log_g, gas, c_bomb = x
        ov = {
            "thermal_soften_per_k": float(k_t),
            "thermal_soften_t_ref_c": float(t_ref),
            "cover_opening_pressure_pa": float(math.exp(log_cover)),
            "orifice_fresh": float(orifice),
        }
        sim = simulate_canister(
            base,
            mats,
            soc=1.0,
            t_start_c=t0,
            m_scale=float(m_scale),
            heater_eff=float(heater),
            g_scale=float(math.exp(log_g)),
            canister_gas_scale=float(gas),
            c_bomb=float(c_bomb),
            fresh_overrides=ov,
            aging_state=zero_age,
            f_deg=0.0,
        )
        return [
            (sim["T_max_surface_c"] - b2["T_max_c"]) / 20.0,
            (sim["P_max_pa"] - b2["P_max_pa"]) / 1.0e5,
            (sim["T_vent_c"] - b2["T_vent_c"]) / 15.0,
            (sim["dt_vent_to_Tpeak_s"] - b2["dt_vent_to_Tpeak_s"]) / 100.0,
        ]

    x0_f = [1.6, 0.03, 80.0, math.log(2.8e6), 0.45, 2.2, math.log(4.0), 0.7, 10.0]
    res_f = least_squares(
        fresh_residuals,
        x0_f,
        bounds=(
            [1.2, 0.015, 50.0, math.log(1.5e6), 0.15, 0.8, math.log(1.0), 0.35, 2.0],
            [2.5, 0.08, 120.0, math.log(4.0e6), 0.85, 2.5, math.log(12.0), 1.2, 14.0],
        ),
        diff_step=1e-3,
        max_nfev=120,
    )
    fresh_ov = {
        "thermal_soften_per_k": float(res_f.x[1]),
        "thermal_soften_t_ref_c": float(res_f.x[2]),
        "cover_opening_pressure_pa": float(math.exp(res_f.x[3])),
        "orifice_fresh": float(res_f.x[4]),
        "opening_pressure_pa": 2.0e6,
    }
    fresh_fix = {
        "m_scale": float(res_f.x[0]),
        "heater_efficiency": float(res_f.x[5]),
        "g_cs_scale": float(math.exp(res_f.x[6])),
        "canister_gas_scale": float(res_f.x[7]),
        "c_bomb_j_per_k": float(res_f.x[8]),
        **fresh_ov,
    }

    def run(ov, age, f_deg, fd):
        return simulate_canister(
            base,
            mats,
            soc=1.0,
            t_start_c=t0,
            m_scale=fd["m_scale"],
            heater_eff=fd["heater_efficiency"],
            g_scale=fd["g_cs_scale"],
            canister_gas_scale=fd["canister_gas_scale"],
            c_bomb=fd["c_bomb_j_per_k"],
            fresh_overrides=ov,
            aging_state=age,
            f_deg=f_deg,
        )

    sim_b2 = run(fresh_ov, zero_age, 0.0, fresh_fix)
    sim_b1 = run(fresh_ov, zero_age, 0.0, fresh_fix)

    # --- Aged states: freeze fresh fixture; fit material aging D + f_deg + gas_mult ---
    def aged_residuals(x, measured):
        D_rust, D_fat, D_c_rust, f_deg, gas_mult = x
        age = {
            "D_disc_fatigue": float(D_fat),
            "D_seat_rust": float(D_rust),
            "D_cover_fatigue": 0.0,
            "D_cover_rust": float(D_c_rust),
        }
        fx = dict(fresh_fix)
        fx["canister_gas_scale"] = float(fresh_fix["canister_gas_scale"]) * float(gas_mult)
        sim = run(fresh_ov, age, float(f_deg), fx)
        # Balance Tmax and T_vent — C1 trades them under frozen HG2 surface lag.
        return [
            (sim["T_max_surface_c"] - measured["T_max_c"]) / 20.0,
            (sim["P_max_pa"] - measured["P_max_pa"]) / 1.5e5,
            (sim["T_vent_c"] - measured["T_vent_c"]) / 15.0,
        ]

    def fit_aged(measured, x0):
        return least_squares(
            lambda x: aged_residuals(x, measured),
            x0,
            bounds=([0.0, 0.0, 0.0, 0.0, 0.7], [1.0, 1.0, 1.0, 0.45, 2.8]),
            diff_step=1e-3,
            max_nfev=140,
        )

    # C2: moderate late vent ~236°C → some rust, mild fade
    res_c2 = fit_aged(c2, [0.28, 0.02, 0.05, 0.08, 1.4])
    age_c2 = {
        "D_disc_fatigue": float(res_c2.x[1]),
        "D_seat_rust": float(res_c2.x[0]),
        "D_cover_fatigue": 0.0,
        "D_cover_rust": float(res_c2.x[2]),
    }
    f_c2 = float(res_c2.x[3])
    gas_c2 = float(res_c2.x[4])
    fx_c2 = dict(fresh_fix)
    fx_c2["canister_gas_scale"] = float(fresh_fix["canister_gas_scale"]) * gas_c2
    sim_c2 = run(fresh_ov, age_c2, f_c2, fx_c2)

    # C1: very late vent ~560°C → strong seize/clog; dP/dt marker near peak.
    # Multi-start ranked by primary-gate failures first (not raw LS cost).
    c1_starts = [
        [0.99, 0.0, 0.2, 0.06, 1.8],
        [1.0, 0.0, 0.25, 0.0, 2.0],
        [1.0, 0.0, 0.3, 0.12, 2.3],
        [0.98, 0.0, 0.2, 0.09, 2.1],
        [1.0, 0.0, 0.15, 0.15, 2.4],
        [1.0, 0.0, 0.2, 0.11, 2.2],
    ]

    def c1_rank(x):
        age = {
            "D_disc_fatigue": float(x[1]),
            "D_seat_rust": float(x[0]),
            "D_cover_fatigue": 0.0,
            "D_cover_rust": float(x[2]),
        }
        fx = dict(fresh_fix)
        fx["canister_gas_scale"] = float(fresh_fix["canister_gas_scale"]) * float(x[4])
        sim = run(fresh_ov, age, float(x[3]), fx)
        pk = pack("tmp", c1, sim, require_pressure=True, timing_primary=False)
        n_fail = sum(0 if g["pass"] else 1 for g in pk["primary_gates"])
        excess = sum(max(0.0, g["abs_error"] - g["tol"]) for g in pk["primary_gates"])
        return (n_fail, excess, float(np.sum(np.square(aged_residuals(x, c1)))), sim, age, float(x[3]), float(x[4]))

    best_c1 = None
    res_c1 = None
    for x0 in c1_starts:
        trial = fit_aged(c1, x0)
        ranked = c1_rank(trial.x)
        if best_c1 is None or ranked[:3] < best_c1[:3]:
            best_c1 = ranked
            res_c1 = trial
    _, _, _, sim_c1, age_c1, f_c1, gas_c1 = best_c1
    fx_c1 = dict(fresh_fix)
    fx_c1["canister_gas_scale"] = float(fresh_fix["canister_gas_scale"]) * gas_c1

    pack_b2 = pack("fit_B2_fresh", b2, sim_b2, require_pressure=True, timing_primary=False)
    pack_b1 = pack("holdout_B1_T", b1, sim_b1, require_pressure=False)
    pack_c2 = pack("fit_C2_aged_mech", c2, sim_c2, require_pressure=True, timing_primary=False)
    pack_c1 = pack("fit_C1_aged_mech", c1, sim_c1, require_pressure=True, timing_primary=False)

    report = {
        "campaign": "kwak-canister-tr-transfer-20261123-r7",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "materials_catalog": str(MATERIALS.relative_to(ROOT)),
        "materials_sha256": sha256_file(MATERIALS),
        "hypothesis": (
            "Per-material aging modes (disc fatigue soften vs seat rust seize/clog vs cover) "
            "plus frozen R1→φ→R2 explain fresh markers and aged vent shifts without "
            "rewriting chemistry rates. Rust blends toward seize_pressure so late vents "
            "are reachable against thermal softening of the foil."
        ),
        "frozen_chemistry": f"examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json#sha256={sha256_file(CHEM)}",
        "rejected": [
            "r4 postvalve_rate_scale",
            "r6 k1/k2 prefactor×88 as HG2 freeze substitute",
            "r7a multiplicative rust (1+beta*D) on already-softened p_disc (cannot reach C1 T_vent)",
        ],
        "dataset": {
            "path": "data/experiments/kwak-tr-osf-c2hnq-2026",
            "doi": "10.17605/OSF.IO/C2HNQ",
            "cell": "INR21700-50E",
        },
        "fresh_fixture": fresh_fix,
        "aging_states": {
            "fresh": zero_age,
            "C2": {
                "state": age_c2,
                "f_deg": f_c2,
                "canister_gas_mult": gas_c2,
                "optimizer": {"cost": float(res_c2.cost), "nfev": int(res_c2.nfev)},
            },
            "C1": {
                "state": age_c1,
                "f_deg": f_c1,
                "canister_gas_mult": gas_c1,
                "optimizer": {"cost": float(res_c1.cost), "nfev": int(res_c1.nfev)},
            },
        },
        "optimizer_fresh": {"cost": float(res_f.cost), "nfev": int(res_f.nfev), "status": int(res_f.status)},
        "results": {
            "fit_B2": pack_b2,
            "holdout_B1": pack_b1,
            "fit_C2_aged": pack_c2,
            "fit_C1_aged": pack_c1,
        },
        "verdict": {
            "fresh_B2_primary_pass": pack_b2["primary_pass"],
            "holdout_B1_tmax_pass": pack_b1["tmax_pass"],
            "aged_C2_primary_pass": pack_c2["primary_pass"],
            "aged_C1_primary_pass": pack_c1["primary_pass"],
            "material_aging_modes_used": True,
            "chemistry_rates_frozen": True,
            # Markers can pass while dt_vent→peak stays secondary-open under frozen HG2.
            "calibration_closed": False,
            "markers_primary_pass": bool(
                pack_b2["primary_pass"] and pack_b1["tmax_pass"] and pack_c2["primary_pass"] and pack_c1["primary_pass"]
            ),
            "hypothesis_supported": bool(
                pack_b2["primary_pass"] and pack_c2["primary_pass"] and pack_c1["primary_pass"]
            ),
        },
        "limits": [
            "D_rust/D_fatigue are TR-conditioned aging states, not yet from KIT lifetime drivers.",
            "Fresh dt_vent→peak remains secondary under frozen HG2 rates.",
            "Aged C1 measured dt_vent→peak≈-11 s; lumped frozen-HG2 surface lag floors near ~100 s, so post-peak T_vent is only partially reachable via clogged dP/dt.",
            "Aged canister_gas_mult is a fixture delivery scale for clogged orifice, not a chemistry rewrite.",
            "Native CUDA material wiring of these aging modes is not in this campaign.",
            "Protected contracts module-4x4 / fsri30-selfheat-selected-059 untouched.",
        ],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2) + "\n"
    (OUT / "report.json").write_text(payload)
    (OUT / "report-final.json").write_text(payload)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(payload)
    print(json.dumps(report["verdict"], indent=2))
    print("fresh_fixture", json.dumps(fresh_fix, indent=2))
    print("age_C2", age_c2, "f_deg", f_c2)
    print("age_C1", age_c1, "f_deg", f_c1)
    for name, pk in [("B2", pack_b2), ("B1", pack_b1), ("C2", pack_c2), ("C1", pack_c1)]:
        print(
            name,
            "primary",
            [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in pk["primary_gates"]],
            "secondary",
            [(g["name"], g["pass"], round(g["abs_error"], 2)) for g in pk["secondary_gates"]],
        )


if __name__ == "__main__":
    main()
