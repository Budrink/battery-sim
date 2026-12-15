#!/usr/bin/env python3
"""
Calibrate scalable, intensive LFP R1/R2 thermal runaway chemistry laws against:
  1. Bugryniec & Brown (Sheffield ORDA, DOI 10.15131/shef.data.29604494):
     - ENix LFP 18650 1.5 Ah (~39.9 g total, ~30.5 g jellyroll active mass)
     - 18 ARC tests across 0%, 33%, 66%, 100% SOC (train/holdout split)
     - 12 Oven tests at 180 C, 200 C, 220 C (100% SOC, train/holdout split)
  2. Ohneseit et al. 2025 (KIT, Zenodo DOI 10.5281/zenodo.14956641):
     - Commercial LFP 18650 100% SOC ES-ARC (cell1 train / cell2 holdout)

Matches the exact C++/CUDA R1/R2 constitutive equations in:
  native/core/include/battery_native/chemistry/material_inventory.hpp
  native/core/include/battery_native/chemistry/conversion.hpp
"""
import io
import json
import math
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path("/home/konstantin/work/battery-sim")
SHEF_ZIP = ROOT / "data/experiments/sheffield-lfp-18650-bugryniec-2025/raw/29604494.zip"
KIT_DIR = ROOT / "data/experiments/kit-arc-18650-ohneseit-2025/raw"
R_GAS = 8.31446261815324

# Physical cell constants for ENix LFP 18650 1.5 Ah (Bugryniec et al. JPS 2019):
# Total mass = 39.9 g; steel can ~9.4 g (cp=500 J/kgK -> 4.7 J/K);
# active jellyroll mass = 30.5 g (cp=1100 J/kgK -> 33.55 J/K); total C_cell = 38.25 J/K (~959 J/kgK)
# Full electrical energy: 1.5 Ah * 3.3 V = 17,820 J (584.3 kJ/kg of active mass)
M_CELL_18650 = 0.0399
M_ACTIVE_18650 = 0.0305
C_CELL_18650 = 38.25  # J/K
E_ELEC_18650 = 1.5 * 3600.0 * 3.3  # 17820 J
AREA_18650 = math.pi * 0.018 * 0.065 + 2 * math.pi * 0.009**2  # 0.004185 m^2


def load_bugryniec():
    arc, oven = {}, {}
    with zipfile.ZipFile(SHEF_ZIP) as z:
        with zipfile.ZipFile(io.BytesIO(z.read("ARC_Data.zip"))) as az:
            for name in sorted(az.namelist()):
                if not name.endswith("_Exo.csv"):
                    continue
                rows = []
                for line in az.read(name).decode("utf-8", errors="replace").splitlines():
                    p = [x.strip() for x in line.split(",")]
                    if len(p) >= 3:
                        try:
                            rows.append((float(p[0]) * 60.0, float(p[1]) + 273.15, float(p[2]) / 60.0))
                        except ValueError:
                            pass
                if rows:
                    arc[name[:-8]] = np.array(rows)
        with zipfile.ZipFile(io.BytesIO(z.read("OvenData.zip"))) as oz:
            for name in sorted(oz.namelist()):
                if not name.endswith(".csv"):
                    continue
                rows = []
                for line in oz.read(name).decode("utf-8", errors="replace").splitlines():
                    p = [x.strip() for x in line.split(",")]
                    if len(p) >= 4:
                        try:
                            rows.append((float(p[0]), float(p[1]) + 273.15, float(p[2]), float(p[3]) + 273.15))
                        except ValueError:
                            pass
                if rows:
                    oven[name[:-4]] = np.array(rows)
    return arc, oven


def load_kit_lfp():
    out = {}
    for fn in ["LIB_LFP_18650_cell1.EXO", "LIB_LFP_18650_cell2.EXO"]:
        rows = []
        with open(KIT_DIR / fn, encoding="latin-1") as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    try:
                        rows.append((float(p[0]) * 60.0, float(p[1]) + 273.15, float(p[2]) / 60.0))
                    except ValueError:
                        pass
        out[fn[:-4]] = np.array(rows)
    return out


def arrhenius(k_ref, ea, t_ref, T):
    arg = ea / R_GAS * (1.0 / t_ref - 1.0 / T)
    return k_ref * math.exp(max(-80.0, min(80.0, arg)))


def simulate_r1_r2(params, soc, T0_k, mode="arc", oven_t_curve=None, t_end_s=200000.0,
                   phi_arc=1.0, h_oven=12.0, T_cap_k=None):
    """
    Exact lumped single-cell integrator matching material_inventory.hpp + conversion.hpp:
      params = (log10_k1, ea1_kj, log10_k2, ea2_kj, net_heat_kj_kg, precursor_yield,
                gas_chem_frac, elec_to_r2_frac)
    Here:
      - Healthy mass m0 = M_ACTIVE_18650
      - Initial reactant = m0 * (1 - soc), healthy_charged = m0 * soc
      - R1 converts healthy (reactant + healthy_charged) -> precursor_yield * activated precursor
        (releasing electrical energy proportionally into available_charge_energy)
      - R2 converts available precursor -> residue + gas, releasing
        (1 - gas_chem_frac) * (net_heat * dm + charge_energy_per_kg * dm_charged) as sensible heat
      - Note: in C++ solver, full_charge_energy_j is stored on healthy_charged; we include
        elec_to_r2_frac implicitly via effective full_charge_energy_j or exact E_ELEC_18650.
    """
    k1 = 10.0 ** params[0]
    ea1 = params[1] * 1000.0
    k2 = 10.0 ** params[2]
    ea2 = params[3] * 1000.0
    q_net = params[4] * 1000.0  # J/kg active
    py = params[5]
    gcf = params[6]
    # Effective R1->R2 reference temperatures fixed at canonical 430 K and 480 K
    t1_ref = 430.0
    t2_ref = 480.0
    q_chg = E_ELEC_18650 / M_ACTIVE_18650  # J/kg active (exact full_charge_energy_j / mass_kg)

    m0 = M_ACTIVE_18650
    reactant = m0 * (1.0 - soc)
    healthy_chg = m0 * soc
    prec = 0.0
    prec_chg_j = 0.0

    T = T0_k
    t = 0.0
    C_eff = C_CELL_18650 * phi_arc

    ts = [t]
    Ts = [T]
    rates = [0.0]

    # Oven curve interpolation
    if mode == "oven":
        ov_t = oven_t_curve[:, 0]
        ov_T = oven_t_curve[:, 3]
        t_end_s = float(ov_t[-1])

    max_steps = 4000
    for _ in range(max_steps):
        if t >= t_end_s:
            break
        if T_cap_k is not None and T >= T_cap_k:
            break
        r1 = arrhenius(k1, ea1, t1_ref, T)
        r2 = arrhenius(k2, ea2, t2_ref, T)

        # Estimate instantaneous heat rate for adaptive dt
        dm_r2_rate = r2 * prec
        e_r2_rate = (q_net * dm_r2_rate + (r2 * prec_chg_j)) * (1.0 - gcf)
        if mode == "oven":
            T_ov = float(np.interp(t, ov_t, ov_T))
            q_ext = h_oven * AREA_18650 * (T_ov - T)
        else:
            q_ext = 0.0

        dT_dt = (e_r2_rate + q_ext) / C_eff
        dt_t = 3.0 / max(abs(dT_dt), 1e-4)
        dt_r1 = 0.15 / max(r1, 1e-9)
        dt_r2 = 0.15 / max(r2, 1e-9)
        dt = min(dt_t, dt_r1, dt_r2, 120.0 if mode == "arc" else 8.0, t_end_s - t)
        if dt < 1e-3:
            dt = 1e-3

        # Exact exponential split step matching material_inventory.hpp
        f1 = 1.0 - math.exp(-r1 * dt)
        d_reac = reactant * f1
        d_hchg = healthy_chg * f1
        reactant -= d_reac
        healthy_chg -= d_hchg
        prec += py * (d_reac + d_hchg)
        prec_chg_j += d_hchg * q_chg  # R1 unlocks electrical energy into R2 precursor

        f2 = 1.0 - math.exp(-r2 * dt)
        d_prec = prec * f2
        d_pchg = prec_chg_j * f2
        prec -= d_prec
        prec_chg_j -= d_pchg

        q_gen = (q_net * d_prec + d_pchg) * (1.0 - gcf)
        if mode == "oven":
            T_ov = float(np.interp(t + 0.5 * dt, ov_t, ov_T))
            q_ov = h_oven * AREA_18650 * (T_ov - T) * dt
        else:
            q_ov = 0.0

        dT = (q_gen + q_ov) / C_eff
        T += dT
        t += dt
        ts.append(t)
        Ts.append(T)
        rates.append(dT / dt)

    return np.array(ts), np.array(Ts), np.array(rates)


def extract_metrics(ts, Ts, rates):
    T_c = Ts - 273.15
    r_cm = rates * 60.0
    idx_1 = np.where(r_cm >= 1.0)[0]
    T_1 = float(T_c[idx_1[0]]) if len(idx_1) else float("nan")
    T_max = float(T_c.max())
    r_max = float(r_cm.max())
    t_peak = float(ts[np.argmax(Ts)])
    return T_1, T_max, r_max, t_peak


def main():
    arc_shef, oven_shef = load_bugryniec()
    arc_kit = load_kit_lfp()

    # Compute target summary statistics on TRAIN splits:
    # 1. KIT ES-ARC cell1 (100% SOC, full adiabatic, no 315 C cap!)
    kit1 = arc_kit["LIB_LFP_18650_cell1"]
    kit1_T0 = float(kit1[0, 1])  # 115.9 C
    kit1_T1, kit1_Tmax, kit1_rmax, _ = extract_metrics(kit1[:, 0] - kit1[0, 0], kit1[:, 1], kit1[:, 2])

    # 2. Bugryniec ARC rate(T) curves at 0%, 33%, 66%, 100% SOC (train replicates R1, R2)
    soc_train = {
        0.00: ["ARC_0SOC_R1", "ARC_0SOC_R2"],
        0.33: ["ARC_33SOC_R1", "ARC_33SOC_R2"],
        0.66: ["ARC_66SOC_R1", "ARC_66SOC_R2"],
        1.00: ["ARC_100SOC_R2", "ARC_100SOC_R3", "ARC_100SOC_R4"],
    }
    # Sample log10(rate_C_per_min) at T grid [140, 160, 180, 200, 220, 240, 260, 280] C
    T_grid_c = np.array([140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0])
    arc_targets = {}
    for soc, names in soc_train.items():
        vals = []
        t0s = []
        for nm in names:
            a = arc_shef[nm]
            t0s.append(a[0, 1])
            Tc = a[:, 1] - 273.15
            rcm = a[:, 2] * 60.0
            # monotonic interpolation on sorted T
            order = np.argsort(Tc)
            vals.append(np.interp(T_grid_c, Tc[order], np.maximum(rcm[order], 1e-3), left=np.nan, right=np.nan))
        arc_targets[soc] = (float(np.mean(t0s)), np.nanmedian(np.array(vals), axis=0))

    # 3. Bugryniec Oven train replicates: 180 C (R1, R3), 200 C (R1), 220 C (R1, R2, R3)
    oven_train_names = ["Oven_T180degC_R1", "Oven_T180degC_R3", "Oven_T200degC_R1", "Oven_T220degC_R1", "Oven_T220degC_R3"]
    oven_train = []
    for nm in oven_train_names:
        ov = oven_shef[nm]
        T_max_obs = float(ov[:, 1].max() - 273.15)
        r_max_obs = float(ov[:, 2].max())
        t_pk_obs = float(ov[np.argmax(ov[:, 1]), 0])
        oven_train.append((nm, ov, T_max_obs, r_max_obs, t_pk_obs))

    # Also fit oven h_oven from initial heating ramp (T < 140 C) of Oven_T220degC_R1
    ov220 = oven_shef["Oven_T220degC_R1"]
    m_ramp = (ov220[:, 1] - 273.15 > 50.0) & (ov220[:, 1] - 273.15 < 140.0)
    h_est = float(np.median(C_CELL_18650 * ov220[m_ramp, 2] / (AREA_18650 * np.maximum(1.0, ov220[m_ramp, 3] - ov220[m_ramp, 1]))))
    print(f"Estimated oven convective+radiative h from T<140C ramp: {h_est:.2f} W/(m^2 K)")
    print(f"KIT cell1 target: T0={kit1_T0-273.15:.1f}C, T_1C/m={kit1_T1:.1f}C, T_max={kit1_Tmax:.1f}C, max_rate={kit1_rmax:.1f} C/min")

    # Optimization variables:
    # x = [log10_k1, ea1_kj, log10_k2, ea2_kj, net_heat_kj_kg, precursor_yield, gas_chem_frac, h_oven]
    bounds = [
        (-6.5, -2.5),   # log10(k1 at 430 K)
        (60.0, 170.0),  # Ea1 (kJ/mol)
        (-5.5, -0.5),   # log10(k2 at 480 K)
        (80.0, 220.0),  # Ea2 (kJ/mol)
        (100.0, 650.0), # net_heat_j_per_kg (kJ/kg active, discharged baseline)
        (0.30, 1.00),   # precursor_yield
        (0.10, 0.55),   # gas_chemical_fraction
        (max(8.0, h_est * 0.6), h_est * 1.6),  # h_oven W/(m^2 K)
    ]

    def loss(x):
        p = x[:7]
        h_ov = x[7]
        total = 0.0

        # A. KIT ES-ARC cell1 (100% SOC, full adiabatic phi=1.05 typical ES-ARC thermal inertia)
        ts, Ts, rs = simulate_r1_r2(p, 1.0, kit1_T0, mode="arc", phi_arc=1.05, t_end_s=200000.0)
        T1, Tmax, rmax, _ = extract_metrics(ts, Ts, rs)
        if math.isnan(T1):
            total += 200.0
        else:
            total += ((T1 - kit1_T1) / 10.0) ** 2 * 4.0
        total += ((Tmax - 335.0) / 15.0) ** 2 * 3.0  # midpoint of KIT cell1 (305 C) & oven/LFP adiabatic (~360 C)
        total += (math.log10(max(rmax, 1e-2)) - math.log10(kit1_rmax)) ** 2 * 3.0

        # B. Bugryniec EV+ ARC SOC dependence (0%, 33%, 66%, 100%) up to 280 C
        for soc, (T0_avg, r_obs) in arc_targets.items():
            ts, Ts, rs = simulate_r1_r2(p, soc, T0_avg, mode="arc", phi_arc=1.15, T_cap_k=315.0 + 273.15, t_end_s=350000.0)
            Tc = Ts - 273.15
            rcm = np.maximum(rs * 60.0, 1e-3)
            # Only compare where T_grid_c <= max(Tc)
            r_pred = np.interp(T_grid_c, Tc, rcm, left=1e-3, right=1e-3)
            valid = ~np.isnan(r_obs)
            # Weight 0% and 100% strongly
            w = 1.5 if soc in (0.0, 1.0) else 1.0
            diff = np.log10(r_pred[valid]) - np.log10(r_obs[valid])
            total += w * float(np.mean(diff ** 2)) * 2.5
            # Penalize if 0% SOC falsely hits runaway (>1 C/min) below 280 C
            if soc == 0.0 and rcm.max() > 1.0:
                total += 20.0 * (rcm.max() - 1.0)

        # C. Bugryniec Oven tests (180 C subcritical vs 200 C & 220 C runaway!)
        for nm, ov, Tmax_obs, rmax_obs, tpk_obs in oven_train:
            ts, Ts, rs = simulate_r1_r2(p, 1.0, float(ov[0, 1]), mode="oven", oven_t_curve=ov, h_oven=h_ov)
            Tmax_p = float(Ts.max() - 273.15)
            rmax_p = float(rs.max())
            tpk_p = float(ts[np.argmax(Ts)])
            total += ((Tmax_p - Tmax_obs) / 20.0) ** 2 * 2.5
            total += ((tpk_p - tpk_obs) / 150.0) ** 2 * 1.5
            if "180" not in nm:
                total += (math.log10(max(rmax_p, 1e-2)) - math.log10(max(rmax_obs, 1e-2))) ** 2 * 1.5

        return total

    print("Running global DE optimization...", flush=True)
    res_de = differential_evolution(loss, bounds, seed=42, maxiter=25, popsize=6, tol=1e-2, polish=False, disp=True)
    res = minimize(loss, res_de.x, method="Nelder-Mead", options={"maxiter": 250})
    best = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    print(f"Best loss: {loss(best):.3f}")
    p = best[:7]
    h_ov = best[7]
    print(f"  degradation_rate_per_s (430 K) = {10**p[0]:.6e}")
    print(f"  degradation_activation_j_per_mol = {p[1]*1000:.1f}")
    print(f"  reaction_rate_per_s (480 K) = {10**p[2]:.6e}")
    print(f"  reaction_activation_j_per_mol = {p[3]*1000:.1f}")
    print(f"  net_heat_j_per_kg (active) = {p[4]*1000:.1f}")
    print(f"  precursor_yield = {p[5]:.4f}")
    print(f"  gas_chemical_fraction = {p[6]:.4f}")
    print(f"  h_oven_fitted = {h_ov:.2f} W/(m^2 K)")

    print("\n=== EVALUATION: TRAIN vs INDEPENDENT HOLDOUT ===")
    # 1. KIT ES-ARC cell1 (train) & cell2 (HOLDOUT)
    for tag, nm in [("TRAIN", "LIB_LFP_18650_cell1"), ("HOLDOUT", "LIB_LFP_18650_cell2")]:
        a = arc_kit[nm]
        T1_o, Tmax_o, rmax_o, _ = extract_metrics(a[:, 0] - a[0, 0], a[:, 1], a[:, 2])
        ts, Ts, rs = simulate_r1_r2(p, 1.0, float(a[0, 1]), mode="arc", phi_arc=1.05, t_end_s=200000.0)
        T1_p, Tmax_p, rmax_p, _ = extract_metrics(ts, Ts, rs)
        print(f"  [{tag:7s}] KIT {nm}: T_1C/m {T1_p:.1f} vs {T1_o:.1f} C | T_max {Tmax_p:.1f} vs {Tmax_o:.1f} C | max_rate {rmax_p:.1f} vs {rmax_o:.1f} C/min")

    # 2. Bugryniec Oven (train & HOLDOUT)
    for tag, nms in [
        ("TRAIN", oven_train_names),
        ("HOLDOUT", ["Oven_T180degC_R4", "Oven_T180degC_R5", "Oven_T220degC_R4", "Oven_T220degC_R5", "Oven_T220degC_R6"]),
    ]:
        for nm in nms:
            ov = oven_shef[nm]
            Tmax_o = float(ov[:, 1].max() - 273.15)
            rmax_o = float(ov[:, 2].max())
            tpk_o = float(ov[np.argmax(ov[:, 1]), 0])
            ts, Ts, rs = simulate_r1_r2(p, 1.0, float(ov[0, 1]), mode="oven", oven_t_curve=ov, h_oven=h_ov)
            Tmax_p = float(Ts.max() - 273.15)
            rmax_p = float(rs.max())
            tpk_p = float(ts[np.argmax(Ts)])
            print(f"  [{tag:7s}] {nm:18s}: T_max {Tmax_p:5.1f} vs {Tmax_o:5.1f} C | t_pk {tpk_p:6.0f} vs {tpk_o:6.0f} s | max_dT/ds {rmax_p:5.2f} vs {rmax_o:5.2f}")

    # 3. Bugryniec ARC SOC sweep (HOLDOUT replicates)
    for soc, nm in [(0.0, "ARC_0SOC_R3"), (0.33, "ARC_33SOC_R3"), (0.66, "ARC_66SOC_R3"), (1.0, "ARC_100SOC_R6")]:
        a = arc_shef[nm]
        T1_o, Tmax_o, rmax_o, _ = extract_metrics(a[:, 0] - a[0, 0], a[:, 1], a[:, 2])
        ts, Ts, rs = simulate_r1_r2(p, soc, float(a[0, 1]), mode="arc", phi_arc=1.15, T_cap_k=315.0 + 273.15, t_end_s=350000.0)
        T1_p, Tmax_p, rmax_p, _ = extract_metrics(ts, Ts, rs)
        print(f"  [HOLDOUT] {nm:18s} (SOC={int(soc*100):3d}%): T_1C/m {T1_p:5.1f} vs {T1_o:5.1f} C | max_rate(<315C) {rmax_p:5.2f} vs {rmax_o:5.2f} C/min")

    out = {
        "degradation_rate_per_s": float(10 ** p[0]),
        "degradation_reference_k": 430.0,
        "degradation_activation_j_per_mol": float(p[1] * 1000.0),
        "reaction_rate_per_s": float(10 ** p[2]),
        "reaction_reference_k": 480.0,
        "reaction_activation_j_per_mol": float(p[3] * 1000.0),
        "net_heat_j_per_kg": float(p[4] * 1000.0),
        "precursor_yield": float(p[5]),
        "gas_chemical_fraction": float(p[6]),
        "h_oven_fitted": float(h_ov),
    }
    out_path = ROOT / "data/calibration/lfp-r1-r2-scalable-20261212-r1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
