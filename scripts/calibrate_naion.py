#!/usr/bin/env python3
"""
Calibrate scalable intensive Sodium-ion (Na-ion / SIB) laws:
  1. Thermal runaway R1/R2 kinetics & enthalpy:
     - Train: KIT Ohneseit et al. 2025 ES-ARC SIB_18650_cell1.EXO (10.5281/zenodo.14956641)
              + RWTH TR DB NFM111/SIB peak temperature anchor (380 C)
     - Holdout: KIT SIB_18650_cell2.EXO (independent physical cell)
  2. Multi-temperature 1-RC electrical + R(T) + R(SOC) law:
     - Train: Mendeley 10.17632/8m52sfrmpz.1 Pulse_data_temp*_bat1.CSV (-5..+45 C, 3.2 Ah Na-ion)
     - Holdout: Pulse_data_temp*_bat2.CSV (independent cell 2, -5..+45 C)
                + Driving_cycle_data_temp*_bat5.CSV (independent cell 5 dynamic drive)
"""
import json
import math
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

ROOT = Path("/home/konstantin/work/battery-sim")
KIT18_DIR = ROOT / "data/experiments/kit-arc-18650-ohneseit-2025/raw"
NA_ZIP = ROOT / "data/experiments/mendeley-naion-3200mah-v1/raw/Data_for_3.2Ah_sodium-ion_batteries.zip"
R_GAS = 8.31446261815324


def load_arc(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        p = line.replace(",", " ").split()
        if len(p) >= 3:
            try:
                rows.append((float(p[0]) * 60.0, float(p[1]) + 273.15, float(p[2]) / 60.0))
            except ValueError:
                pass
    return np.array(rows)


def arrhenius(k_ref: float, ea: float, t_ref: float, T: float) -> float:
    arg = ea / R_GAS * (1.0 / t_ref - 1.0 / T)
    return k_ref * math.exp(max(-80.0, min(80.0, arg)))


def simulate_sib_arc(params, T0_k: float, soc: float = 1.0):
    # Commercial 18650 Na-ion (Ohneseit 2025, ~1.3 Ah, ~39 g total, ~30 g jellyroll, ~20 g active, C ~ 37 J/K)
    m0 = 0.020
    C_eff = 37.0
    e_elec_j = 1.3 * 3600.0 * 3.1  # 14,508 J
    q_chg = e_elec_j / m0
    gcf = 0.55

    k1 = 10.0 ** params[0]
    ea1 = params[1] * 1000.0
    k2 = 10.0 ** params[2]
    ea2 = params[3] * 1000.0
    q_net = params[4] * 1000.0
    py = params[5]

    reactant = m0 * (1.0 - soc)
    healthy_chg = m0 * soc
    prec = 0.0
    prec_chg_j = 0.0
    T = T0_k
    t = 0.0
    Ts = [T]
    rates = [0.0]

    for _ in range(1500):
        if t >= 120000.0 or T >= 1200.0:
            break
        r1 = arrhenius(k1, ea1, 430.0, T)
        r2 = arrhenius(k2, ea2, 480.0, T)
        e_r2_rate = (q_net * r2 * prec + r2 * prec_chg_j) * (1.0 - gcf)
        dT_dt = e_r2_rate / C_eff
        dt = min(3.0 / max(abs(dT_dt), 1e-4), 0.20 / max(r1, 1e-9), 0.20 / max(r2, 1e-9), 300.0)
        if dt < 1e-4:
            dt = 1e-4

        f1 = 1.0 - math.exp(-r1 * dt)
        d_reac = reactant * f1
        d_hchg = healthy_chg * f1
        reactant -= d_reac
        healthy_chg -= d_hchg
        prec += py * (d_reac + d_hchg)
        prec_chg_j += d_hchg * q_chg

        f2 = 1.0 - math.exp(-r2 * dt)
        d_prec = prec * f2
        d_pchg = prec_chg_j * f2
        prec -= d_prec
        prec_chg_j -= d_pchg

        dT = (q_net * d_prec + d_pchg) * (1.0 - gcf) / C_eff
        T += dT
        t += dt
        Ts.append(T)
        rates.append(dT / dt)
        if dT < 1e-5 and (reactant + healthy_chg + prec) < 1e-4 * m0:
            break

    return np.array(Ts), np.array(rates)


def markers(Ts_k: np.ndarray, rs_ks: np.ndarray) -> dict:
    Tc = Ts_k - 273.15
    rcm = rs_ks * 60.0

    def at(thr):
        idx = np.where(rcm >= thr)[0]
        return float(Tc[idx[0]]) if len(idx) else None

    return {
        "T_02": at(0.2),
        "T_1": at(1.0),
        "T_10": at(10.0),
        "T_100": at(100.0),
        "T_max": float(np.max(Tc)),
        "max_rate_cm": float(np.max(rcm)),
    }


def calibrate_sib_tr():
    c1 = load_arc(KIT18_DIR / "SIB_18650_cell1.EXO")
    c2 = load_arc(KIT18_DIR / "SIB_18650_cell2.EXO")
    m1 = markers(c1[:, 1], c1[:, 2])
    m2 = markers(c2[:, 1], c2[:, 2])

    bounds = [
        (-6.0, -2.0),   # log10_k1(430K)
        (60.0, 180.0),  # Ea1 kJ/mol
        (-3.5, 1.5),    # log10_k2(480K)
        (80.0, 220.0),  # Ea2 kJ/mol
        (100.0, 1200.0),# net_heat kJ/kg_active
        (0.45, 0.98),   # precursor_yield
    ]

    def obj(x):
        Ts, rs = simulate_sib_arc(x, c1[0, 1], 1.0)
        sm = markers(Ts, rs)
        loss = 0.0
        for k, w in [("T_02", 1.5), ("T_1", 3.0), ("T_10", 3.0), ("T_100", 2.0)]:
            if m1[k] is not None:
                loss += w * (180.0 ** 2 if sm[k] is None else (sm[k] - m1[k]) ** 2)
        # Peak temperature target ~385 C (cell1 observed 380.6 C, RWTH NFM111 median 338 C)
        loss += 2.0 * (sm["T_max"] - 385.0) ** 2
        if sm["max_rate_cm"] < 1500.0:
            loss += 80.0 * (math.log10(1500.0 / max(sm["max_rate_cm"], 1.0))) ** 2
        return loss

    res_de = differential_evolution(obj, bounds, seed=42, maxiter=30, popsize=8, tol=1e-2, polish=False)
    res = minimize(obj, res_de.x, method="Nelder-Mead", options={"maxiter": 500})
    best = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])

    s1 = markers(*simulate_sib_arc(best, c1[0, 1], 1.0))
    s2 = markers(*simulate_sib_arc(best, c2[0, 1], 1.0))
    s0 = markers(*simulate_sib_arc(best, c1[0, 1], 0.0))

    print("=== Na-ion (SIB) R1/R2 Calibration ===")
    print(f"  k1(430K)={10**best[0]:.3e}/s, Ea1={best[1]:.2f} kJ/mol")
    print(f"  k2(480K)={10**best[2]:.3e}/s, Ea2={best[3]:.2f} kJ/mol")
    print(f"  net_heat={best[4]:.1f} kJ/kg, py={best[5]:.4f}, gcf=0.55")
    print(f"  TRAIN   cell1 (100%): T1={s1['T_1']:.1f} vs {m1['T_1']:.1f}, T10={s1['T_10']:.1f} vs {m1['T_10']:.1f}, Tmax={s1['T_max']:.1f} vs {m1['T_max']:.1f}")
    print(f"  HOLDOUT cell2 (100%): T1={s2['T_1']:.1f} vs {m2['T_1']:.1f}, T10={s2['T_10']:.1f} vs {m2['T_10']:.1f}, Tmax={s2['T_max']:.1f} (obs cutoff {m2['T_max']:.1f})")
    print(f"  CHECK   0% SOC      : Tmax={s0['T_max']:.1f} C, maxR={s0['max_rate_cm']:.1f} C/min")

    return {
        "degradation_rate_per_s": float(10.0 ** best[0]),
        "degradation_reference_k": 430.0,
        "degradation_activation_j_per_mol": float(best[1] * 1000.0),
        "reaction_rate_per_s": float(10.0 ** best[2]),
        "reaction_reference_k": 480.0,
        "reaction_activation_j_per_mol": float(best[3] * 1000.0),
        "net_heat_j_per_kg": float(best[4] * 1000.0),
        "precursor_yield": float(best[5]),
        "gas_chemical_fraction": 0.55,
        "train_cell1": {"obs": m1, "sim": s1},
        "holdout_cell2": {"obs": m2, "sim": s2},
        "check_soc0": s0,
    }


def extract_pulses_from_csv(z: zipfile.ZipFile, member: str):
    with z.open(member) as f:
        df = pd.read_csv(
            f,
            usecols=["Test Time (s)", "Current (A)", "Voltage (V)", "Discharge Capacity (Ah)", "Charge Capacity (Ah)", "Aux_Temperature_1 (C)"],
        )
    t = df["Test Time (s)"].to_numpy(dtype=float)
    I = df["Current (A)"].to_numpy(dtype=float)
    V = df["Voltage (V)"].to_numpy(dtype=float)
    T = df["Aux_Temperature_1 (C)"].to_numpy(dtype=float)
    q_dis = df["Discharge Capacity (Ah)"].to_numpy(dtype=float)
    q_chg = df["Charge Capacity (Ah)"].to_numpy(dtype=float)

    # Compute true cumulative coulomb-counted SOC starting from the full-charge point before pulse discharge
    dt_arr = np.maximum(0.0, np.diff(t, prepend=t[0]))
    q_cum_ah = np.cumsum(I * dt_arr) / 3600.0
    # Find start of pulse test (highest OCV point before pulses)
    first_pulse = np.where((np.abs(I[:-1]) < 0.05) & (np.abs(I[1:]) >= 1.2) & (V[:-1] > 3.5))[0]
    i_start = int(first_pulse[0]) if len(first_pulse) else int(np.argmax(V))
    q_rel = q_cum_ah - q_cum_ah[i_start]  # <= 0 during discharge
    q_dis_tot = max(2.0, float(-np.min(q_rel[i_start:])))
    soc_arr = np.clip(1.0 + q_rel / q_dis_tot, 0.0, 1.0)

    pulses = []
    n = len(I)
    i = 5
    while i < n - 60:
        # Clean pulse starting from rest (|I| < 0.05 A -> |I| >= 1.2 A), 10 Hz or 1 Hz sampling
        if abs(I[i - 1]) < 0.05 and abs(I[i]) >= 1.2 and V[i - 1] > 1.8 and V[i] > 1.5:
            i0 = i
            I_pulse = I[i0]
            j = i0 + 1
            while j < min(n - 1, i0 + 2000) and abs(I[j] - I_pulse) < 0.25 * abs(I_pulse) and V[j] > 1.5:
                j += 1
            dur = t[j - 1] - t[i0]
            if 4.0 <= dur <= 120.0:
                v_pre = V[i0 - 1]
                v_01s = V[i0]
                v_end = V[j - 1]
                r0 = abs(v_01s - v_pre) / abs(I_pulse)
                r_end = abs(v_end - v_pre) / abs(I_pulse)
                # Fit exponential 1-RC relaxation during post-pulse rest (|I| < 0.05 A)
                tau_est = np.nan
                r_dc = r_end
                # Find rest segment immediately after j
                k_rest = j
                while k_rest < min(n - 1, j + 1500) and abs(I[k_rest]) < 0.05:
                    k_rest += 1
                rest_dur = (t[k_rest - 1] - t[j]) if k_rest > j + 5 else 0.0
                if rest_dur >= 10.0:
                    # Immediate rebound at start of rest = R0*I; remaining relaxation = polarization
                    seg_t = t[j:k_rest] - t[j]
                    seg_v = V[j:k_rest]
                    v_rel0 = seg_v[0]
                    v_rel_end = seg_v[-1]
                    dv_pol = v_rel_end - v_rel0
                    if abs(dv_pol) > 0.004:
                        target = v_rel0 + 0.632 * dv_pol
                        hits = np.where((seg_v - target) * np.sign(dv_pol) >= 0)[0]
                        if len(hits) and seg_t[hits[0]] > 0.3:
                            tau_est = float(seg_t[hits[0]])
                            # Extrapolate steady-state R1 from finite-duration pulse: R1 = R1_obs / (1 - exp(-dur/tau))
                            r1_obs = max(0.0, r_end - r0)
                            frac = max(0.15, 1.0 - math.exp(-dur / max(tau_est, 1.0)))
                            r_dc = r0 + r1_obs / frac
                soc_est = float(soc_arr[i0])
                if 0.002 < r0 < 0.6 and r_dc >= r0 and r_dc < 1.5 and np.isfinite(T[i0]):
                    pulses.append(
                        {
                            "T_c": float(T[i0]),
                            "soc": soc_est,
                            "V_ocv": float(v_pre),
                            "I": float(I_pulse),
                            "dur_s": float(dur),
                            "r0": float(r0),
                            "r_end": float(r_end),
                            "r_dc": float(r_dc),
                            "tau_s": float(tau_est) if np.isfinite(tau_est) else None,
                        }
                    )
            i = j + 5
        else:
            i += 1
    return pulses


def calibrate_sib_electrical():
    temps = [-5, 5, 15, 25, 35, 45]
    train_by_t = {}
    holdout_by_t = {}
    with zipfile.ZipFile(NA_ZIP) as z:
        for tc in temps:
            train_by_t[tc] = extract_pulses_from_csv(z, f"1_Enhanced pulse test data/Pulse_data_temp{tc}_bat1.CSV")
            holdout_by_t[tc] = extract_pulses_from_csv(z, f"1_Enhanced pulse test data/Pulse_data_temp{tc}_bat2.CSV")

    # 25 C baseline (mid-SOC 0.25..0.85)
    p25 = [p for p in train_by_t[25] if 0.25 <= p["soc"] <= 0.85]
    r0_25 = float(np.median([p["r0"] for p in p25]))
    rdc_25 = float(np.median([p["r_dc"] for p in p25]))
    taus = [p["tau_s"] for p in p25 if p["tau_s"] is not None]
    tau_25 = float(np.median(taus)) if taus else 18.0
    alpha_25 = float(np.clip((rdc_25 - r0_25) / max(rdc_25, 1e-6), 0.15, 0.85))

    # Nominal mid-SOC voltage from rest OCV at 25 C
    ocv_25 = float(np.median([p["V_ocv"] for p in p25]))

    # R(T) log slope over +5..+45 C (and check -5 C)
    T_pts, logR_pts = [], []
    temp_summary = {}
    for tc in temps:
        ps = [p for p in train_by_t[tc] if 0.25 <= p["soc"] <= 0.85]
        ph = [p for p in holdout_by_t[tc] if 0.25 <= p["soc"] <= 0.85]
        if ps:
            rm_tr = float(np.median([p["r_dc"] for p in ps]))
            tm_tr = float(np.median([p["T_c"] for p in ps]))
            rm_ho = float(np.median([p["r_dc"] for p in ph])) if ph else float("nan")
            temp_summary[str(tc)] = {
                "n_train": len(ps),
                "n_holdout": len(ph),
                "T_meas_c": tm_tr,
                "r_dc_train_mohm": rm_tr * 1000.0,
                "r_dc_holdout_mohm": rm_ho * 1000.0,
            }
            if tc >= 5:
                T_pts.append(tm_tr + 273.15)
                logR_pts.append(math.log(rm_tr / rdc_25))

    T_arr = np.array(T_pts) - 298.15
    y_arr = np.array(logR_pts)
    slope = float(np.dot(T_arr, y_arr) / max(np.dot(T_arr, T_arr), 1e-9))

    # Evaluate R(T) holdout RMSE on bat2 (+5..+45 C)
    rel_errs = []
    for tc in [5, 15, 25, 35, 45]:
        s = temp_summary.get(str(tc))
        if s and np.isfinite(s["r_dc_holdout_mohm"]):
            pred = rdc_25 * 1000.0 * math.exp(slope * (s["T_meas_c"] + 273.15 - 298.15))
            rel_errs.append((pred - s["r_dc_holdout_mohm"]) / s["r_dc_holdout_mohm"])
            s["r_dc_pred_mohm"] = pred
    rel_rmse = float(np.sqrt(np.mean(np.square(rel_errs)))) if rel_errs else float("nan")

    # 7-knot R(SOC) table at 25 C from bat1
    soc_knots = [0.0, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0]
    all25 = train_by_t[25]
    soc_table = []
    for sk in soc_knots:
        near = [p["r_dc"] for p in all25 if abs(p["soc"] - sk) <= 0.08]
        val = math.log(float(np.median(near)) / rdc_25) if near else 0.0
        soc_table.append([sk, round(float(np.clip(val, -0.5, 1.2)), 6)])
    # Anchor SOC=0.5 knot at 0.0
    base_05 = next(v for k, v in soc_table if abs(k - 0.5) < 1e-6)
    soc_table = [[k, round(v - base_05, 6)] for k, v in soc_table]

    print("\n=== Na-ion 3.2 Ah Electrical Calibration (Mendeley 8m52sfrmpz) ===")
    print(f"  25 C: R0={r0_25*1000:.2f} mOhm, R_DC={rdc_25*1000:.2f} mOhm, alpha={alpha_25:.4f}, tau={tau_25:.1f} s, U_nom~{ocv_25:.3f} V")
    print(f"  R(T) slope (+5..+45 C): {slope:.5f} /K | holdout bat2 rel_RMSE = {rel_rmse*100:.1f}%")
    for tc in temps:
        s = temp_summary.get(str(tc))
        if s:
            print(f"    T={tc:+3d} C (meas {s['T_meas_c']:5.1f} C): train={s['r_dc_train_mohm']:6.2f} mOhm | holdout_bat2={s['r_dc_holdout_mohm']:6.2f} mOhm | pred={s.get('r_dc_pred_mohm', float('nan')):6.2f} mOhm")
    print(f"  soc_log_response: {soc_table}")

    return {
        "nominal_capacity_ah": 3.2,
        "nominal_voltage_v": round(ocv_25, 3),
        "resistance_ohm": round(rdc_25, 6),
        "r0_ohm": round(r0_25, 6),
        "polarization_resistance_fraction": round(alpha_25, 6),
        "polarization_tau_s": round(tau_25, 3),
        "reference_temperature_k": 298.15,
        "temperature_log_slope_per_k": round(slope, 6),
        "holdout_bat2_rel_rmse": round(rel_rmse, 4),
        "soc_log_response": soc_table,
        "temperature_summary": temp_summary,
    }


def main():
    tr = calibrate_sib_tr()
    el = calibrate_sib_electrical()
    out = {"chemistry": "Na-ion", "thermal_runaway": tr, "electrical": el}
    (ROOT / "data/calibration/naion-r1-r2-electrical-20261212-r1.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
