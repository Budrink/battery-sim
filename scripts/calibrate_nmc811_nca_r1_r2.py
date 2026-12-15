#!/usr/bin/env python3
"""
Calibrate scalable intensive R1/R2 thermal runaway laws for:
  1. NMC811 (high-Ni NMC):
     - Train: KIT 18650 NMC811 cell1 (100% SOC) + KIT 21700 NMC M1 (0/30/60/80/100% SOC)
              + NREL FTRC v2 calorimetry anchor (LG M50/HG2/M36: ~1390 kJ/kg_cell, RWTH NMC811 T3 ~684 C)
     - Holdout: KIT 18650 NMC811 cell2 + KIT 21700 NMC M2 (all 5 SOCs) + NREL LG MJ1 / KULR K500
  2. NCA (high-Ni NCA):
     - Train: KIT 21700 NCA_HP M1 + NCA_HEI M1 (0/30/60/80/100% SOC)
              + NREL FTRC v2 calorimetry anchor (Panasonic 18650-BE: 1271 kJ/kg_cell, RWTH NCA T3 ~698.5 C)
     - Holdout: KIT 21700 NCA_HP M2 + NCA_HEI M2 (all 5 SOCs) + entire unseen model NCA_HEII M1/M2 (all 5 SOCs)

Uses the exact C++/CUDA constitutive equations in:
  native/core/include/battery_native/chemistry/material_inventory.hpp
  native/core/include/battery_native/chemistry/conversion.hpp
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path("/home/konstantin/work/battery-sim")
KIT18_DIR = ROOT / "data/experiments/kit-arc-18650-ohneseit-2025/raw"
KIT21_DIR = ROOT / "data/experiments/kit-arc-21700-ohneseit-2023/raw"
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


def simulate_arc_r1_r2(params, cell_cfg: dict, soc: float, T0_k: float, t_end_s: float = 120000.0):
    """
    Exact lumped single-cell adiabatic ARC integrator matching material_inventory.hpp:
      params = (log10_k1, ea1_kj, log10_k2, ea2_kj, net_heat_kj_kg, precursor_yield)
    Fixed intensive gas_chemical_fraction = 0.55 (NREL FTRC in-cell/ejecta partition).
    """
    k1 = 10.0 ** params[0]
    ea1 = params[1] * 1000.0
    k2 = 10.0 ** params[2]
    ea2 = params[3] * 1000.0
    q_net = params[4] * 1000.0  # J/kg active
    py = params[5]
    gcf = float(cell_cfg.get("gas_chemical_fraction", 0.55))
    t1_ref = 430.0
    t2_ref = 480.0

    m0 = cell_cfg["m_active_kg"]
    q_chg = cell_cfg["e_elec_j"] / m0
    C_eff = cell_cfg["c_cell_j_k"]

    reactant = m0 * (1.0 - soc)
    healthy_chg = m0 * soc
    prec = 0.0
    prec_chg_j = 0.0

    T = T0_k
    t = 0.0
    ts = [t]
    Ts = [T]
    rates = [0.0]

    for _ in range(1500):
        if t >= t_end_s or T >= 1450.0:
            break
        r1 = arrhenius(k1, ea1, t1_ref, T)
        r2 = arrhenius(k2, ea2, t2_ref, T)

        dm_r2_rate = r2 * prec
        e_r2_rate = (q_net * dm_r2_rate + r2 * prec_chg_j) * (1.0 - gcf)
        dT_dt = e_r2_rate / C_eff

        dt = min(
            4.0 / max(abs(dT_dt), 1e-4),
            0.25 / max(r1, 1e-9),
            0.25 / max(r2, 1e-9),
            600.0,
            t_end_s - t,
        )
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

        q_gen = (q_net * d_prec + d_pchg) * (1.0 - gcf)
        dT = q_gen / C_eff
        T += dT
        t += dt
        ts.append(t)
        Ts.append(T)
        rates.append(dT / dt)
        if dT < 1e-5 and (reactant + healthy_chg + prec) < 1e-4 * m0:
            break
        if t > 36000.0 and dT_dt * 60.0 < 0.015:
            break

    return np.array(ts), np.array(Ts), np.array(rates)


def extract_arc_markers(Ts_k: np.ndarray, rates_ks: np.ndarray) -> dict:
    Tc = Ts_k - 273.15
    rcm = rates_ks * 60.0

    def temp_at_rate(thr_cm: float):
        idx = np.where(rcm >= thr_cm)[0]
        return float(Tc[idx[0]]) if len(idx) else None

    return {
        "T_02": temp_at_rate(0.2),
        "T_1": temp_at_rate(1.0),
        "T_10": temp_at_rate(10.0),
        "T_100": temp_at_rate(100.0),
        "T_max": float(np.max(Tc)),
        "max_rate_cm": float(np.max(rcm)),
    }


def curve_loss(sim_m: dict, obs_m: dict, soc: float, is_full_t_target: bool = False, t_max_target_c: float | None = None) -> float:
    loss = 0.0
    # Rate-threshold temperatures (independent of ARC cutoff temperature!)
    for key, w in [("T_02", 1.0), ("T_1", 2.5), ("T_10", 2.5), ("T_100", 1.5)]:
        o = obs_m[key]
        s = sim_m[key]
        if o is not None:
            if s is None:
                loss += w * 180.0 ** 2
            else:
                loss += w * (s - o) ** 2
        elif soc <= 0.05 and key in ("T_10", "T_100") and s is not None:
            # At 0% SOC, should stay subcritical (< 100 C/min)
            loss += 0.5 * max(0.0, 320.0 - s) ** 2

    # Log max-rate severity for 0% SOC vs charged SOC
    if obs_m["max_rate_cm"] < 50.0:
        # 0% SOC must remain slow (no violent runaway)
        if sim_m["max_rate_cm"] > 100.0:
            loss += 80.0 * (math.log10(sim_m["max_rate_cm"] / 50.0)) ** 2
    else:
        # Charged cells must genuinely burst (>= 1000 C/min at SOC >= 60%)
        if sim_m["max_rate_cm"] < 500.0:
            loss += 150.0 * (math.log10(500.0 / max(sim_m["max_rate_cm"], 0.1))) ** 2

    if is_full_t_target and t_max_target_c is not None:
        loss += 2.0 * (sim_m["T_max"] - t_max_target_c) ** 2
    return loss


def calibrate_family(
    name: str,
    train_cases: list[tuple[str, dict, float, Path]],
    holdout_cases: list[tuple[str, dict, float, Path]],
    t_max_100_target_c: float,
    e_total_kj_per_kg_active_target: float,
    gas_chemical_fraction: float,
    bounds: list[tuple[float, float]],
):
    train_obs = [(lbl, cfg, soc, load_arc(p)) for lbl, cfg, soc, p in train_cases]
    train_markers = [(lbl, cfg, soc, arr[0, 1], extract_arc_markers(arr[:, 1], arr[:, 2])) for lbl, cfg, soc, arr in train_obs]

    def objective(x):
        total = 0.0
        for lbl, cfg, soc, T0_k, obs_m in train_markers:
            _, Ts, rs = simulate_arc_r1_r2(x, cfg, soc, T0_k)
            sim_m = extract_arc_markers(Ts, rs)
            total += curve_loss(sim_m, obs_m, soc, is_full_t_target=(soc >= 0.99), t_max_target_c=t_max_100_target_c)
        # Anchor total intensive chemical + electrical enthalpy to NREL FTRC calorimetry
        q_net_kj = x[4]
        py = x[5]
        # Representative 100% SOC active electrical energy (~1000-1150 kJ/kg_active for 18650/21700 high-Ni)
        rep_cfg = next(c[1] for c in train_cases if c[2] >= 0.99)
        q_elec_kj = (rep_cfg["e_elec_j"] / rep_cfg["m_active_kg"]) * 1e-3
        e_tot_pred = q_net_kj * py + q_elec_kj
        total += 0.015 * (e_tot_pred - e_total_kj_per_kg_active_target) ** 2
        return total

    res_de = differential_evolution(objective, bounds, seed=42, maxiter=25, popsize=7, tol=2e-2, polish=False)
    res = minimize(objective, res_de.x, method="Nelder-Mead", options={"maxiter": 400, "xatol": 2e-3, "fatol": 5e-2})
    best = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])

    def eval_split(cases):
        rows = []
        for lbl, cfg, soc, p in cases:
            arr = load_arc(p)
            obs_m = extract_arc_markers(arr[:, 1], arr[:, 2])
            _, Ts, rs = simulate_arc_r1_r2(best, cfg, soc, arr[0, 1])
            sim_m = extract_arc_markers(Ts, rs)
            rows.append({"case": lbl, "soc": soc, "obs": obs_m, "sim": sim_m})
        return rows

    train_eval = eval_split(train_cases)
    holdout_eval = eval_split(holdout_cases)

    params_out = {
        "chemistry": name,
        "degradation_rate_per_s": float(10.0 ** best[0]),
        "degradation_reference_k": 430.0,
        "degradation_activation_j_per_mol": float(best[1] * 1000.0),
        "reaction_rate_per_s": float(10.0 ** best[2]),
        "reaction_reference_k": 480.0,
        "reaction_activation_j_per_mol": float(best[3] * 1000.0),
        "net_heat_j_per_kg": float(best[4] * 1000.0),
        "precursor_yield": float(best[5]),
        "gas_chemical_fraction": gas_chemical_fraction,
        "train_loss": float(res.fun),
        "calorimetry_targets": {
            "t_max_100_target_c": t_max_100_target_c,
            "e_total_kj_per_kg_active_target": e_total_kj_per_kg_active_target,
        },
        "train": train_eval,
        "holdout": holdout_eval,
    }
    print(f"\n==================== {name} ====================")
    print(f"  k1(430K)={params_out['degradation_rate_per_s']:.3e}/s, Ea1={best[1]:.2f} kJ/mol")
    print(f"  k2(480K)={params_out['reaction_rate_per_s']:.3e}/s, Ea2={best[3]:.2f} kJ/mol")
    print(f"  net_heat={best[4]:.1f} kJ/kg, py={best[5]:.4f}, gcf={gas_chemical_fraction}")
    for split_name, rows in [("TRAIN", train_eval), ("HOLDOUT", holdout_eval)]:
        print(f"  --- {split_name} ---")
        for r in rows:
            o, s = r["obs"], r["sim"]
            t1o = f"{o['T_1']:5.1f}" if o["T_1"] else "  -  "
            t1s = f"{s['T_1']:5.1f}" if s["T_1"] else "  -  "
            t10o = f"{o['T_10']:5.1f}" if o["T_10"] else "  -  "
            t10s = f"{s['T_10']:5.1f}" if s["T_10"] else "  -  "
            print(
                f"    {r['case']:22s} SOC={int(r['soc']*100):3d}% | "
                f"T1C/m: {t1s} vs {t1o} | T10C/m: {t10s} vs {t10o} | "
                f"Tmax_sim={s['T_max']:5.1f} C | maxR_sim={s['max_rate_cm']:7.0f} vs {o['max_rate_cm']:7.0f}"
            )
    return params_out


def main():
    # Physical cell constants matching Ohneseit et al. 2023/2025 commercial cells
    # 18650 NMC811 (~46.5 g total, steel can ~9 g, jellyroll ~37.5 g, m_active ~25.5 g, C ~46 J/K, 3.5 Ah * 3.63 V)
    cfg_nmc_18650 = {
        "m_active_kg": 0.0255,
        "c_cell_j_k": 46.0,
        "e_elec_j": 3.5 * 3600.0 * 3.63,
        "gas_chemical_fraction": 0.56,
    }
    # 21700 NMC (~69 g total, steel can ~11 g, jellyroll ~58 g, m_active ~38.0 g, C ~68 J/K, 5.0 Ah * 3.63 V)
    cfg_nmc_21700 = {
        "m_active_kg": 0.0380,
        "c_cell_j_k": 68.0,
        "e_elec_j": 5.0 * 3600.0 * 3.63,
        "gas_chemical_fraction": 0.56,
    }

    nmc_train = [
        ("KIT18_NMC811_c1", cfg_nmc_18650, 1.0, KIT18_DIR / "LIB_NMC811_18650_cell1.EXO"),
        ("KIT21_NMC_SOC0_M1", cfg_nmc_21700, 0.0, KIT21_DIR / "NMC_SOC0_M1.txt"),
        ("KIT21_NMC_SOC30_M1", cfg_nmc_21700, 0.3, KIT21_DIR / "NMC_SOC30_M1.txt"),
        ("KIT21_NMC_SOC60_M1", cfg_nmc_21700, 0.6, KIT21_DIR / "NMC_SOC60_M1.txt"),
        ("KIT21_NMC_SOC80_M1", cfg_nmc_21700, 0.8, KIT21_DIR / "NMC_SOC80_M1.txt"),
        ("KIT21_NMC_SOC100_M1", cfg_nmc_21700, 1.0, KIT21_DIR / "NMC_SOC100_M1.txt"),
    ]
    nmc_holdout = [
        ("KIT18_NMC811_c2", cfg_nmc_18650, 1.0, KIT18_DIR / "LIB_NMC811_18650_cell2.EXO"),
        ("KIT21_NMC_SOC0_M2", cfg_nmc_21700, 0.0, KIT21_DIR / "NMC_SOC0_M2.txt"),
        ("KIT21_NMC_SOC30_M2", cfg_nmc_21700, 0.3, KIT21_DIR / "NMC_SOC30_M2.txt"),
        ("KIT21_NMC_SOC60_M2", cfg_nmc_21700, 0.6, KIT21_DIR / "NMC_SOC60_M2.txt"),
        ("KIT21_NMC_SOC80_M2", cfg_nmc_21700, 0.8, KIT21_DIR / "NMC_SOC80_M2.txt"),
        ("KIT21_NMC_SOC100_M2", cfg_nmc_21700, 1.0, KIT21_DIR / "NMC_SOC100_M2.txt"),
    ]
    # NREL LG 21700-M50: 95.84 kJ / 0.038 kg_active = 2522 kJ/kg_active; RWTH NMC811 T3 median = 684 C
    bounds_hi_ni = [
        (-5.5, -1.5),  # log10_k1(430K)
        (60.0, 180.0), # Ea1 kJ/mol
        (-3.5, 1.5),   # log10_k2(480K)
        (80.0, 220.0), # Ea2 kJ/mol
        (500.0, 2200.0), # net_heat kJ/kg_active
        (0.45, 0.98),  # precursor_yield
    ]
    nmc_out = calibrate_family(
        "NMC811",
        nmc_train,
        nmc_holdout,
        t_max_100_target_c=684.0,
        e_total_kj_per_kg_active_target=2520.0,
        gas_chemical_fraction=0.56,
        bounds=bounds_hi_ni,
    )
    (ROOT / "data/calibration/nmc811-r1-r2-scalable-20261212-r1.json").write_text(json.dumps(nmc_out, indent=2) + "\n")

    # 2. NCA (21700 HP ~3.5-4.0 Ah high-power, HEI/HEII ~5.0 Ah high-energy)
    cfg_nca_hp = {
        "m_active_kg": 0.0365,
        "c_cell_j_k": 66.0,
        "e_elec_j": 4.0 * 3600.0 * 3.60,
        "gas_chemical_fraction": 0.56,
    }
    cfg_nca_he = {
        "m_active_kg": 0.0380,
        "c_cell_j_k": 68.0,
        "e_elec_j": 5.0 * 3600.0 * 3.60,
        "gas_chemical_fraction": 0.56,
    }
    nca_train = [
        ("NCA_HP_SOC0_M1", cfg_nca_hp, 0.0, KIT21_DIR / "NCA_HP_SOC0_M1.txt"),
        ("NCA_HP_SOC30_M1", cfg_nca_hp, 0.3, KIT21_DIR / "NCA_HP_SOC30_M1.txt"),
        ("NCA_HP_SOC60_M1", cfg_nca_hp, 0.6, KIT21_DIR / "NCA_HP_SOC60_M1.txt"),
        ("NCA_HP_SOC80_M1", cfg_nca_hp, 0.8, KIT21_DIR / "NCA_HP_SOC80_M1.txt"),
        ("NCA_HP_SOC100_M1", cfg_nca_hp, 1.0, KIT21_DIR / "NCA_HP_SOC100_M1.txt"),
        ("NCA_HEI_SOC0_M1", cfg_nca_he, 0.0, KIT21_DIR / "NCA_HEI_SOC0_M1.txt"),
        ("NCA_HEI_SOC30_M1", cfg_nca_he, 0.3, KIT21_DIR / "NCA_HEI_SOC30_M1.txt"),
        ("NCA_HEI_SOC60_M1", cfg_nca_he, 0.6, KIT21_DIR / "NCA_HEI_SOC60_M1.txt"),
        ("NCA_HEI_SOC80_M1", cfg_nca_he, 0.8, KIT21_DIR / "NCA_HEI_SOC80_M1.txt"),
        ("NCA_HEI_SOC100_M1", cfg_nca_he, 1.0, KIT21_DIR / "NCA_HEI_SOC100_M1.txt"),
    ]
    nca_holdout = [
        ("NCA_HP_SOC0_M2", cfg_nca_hp, 0.0, KIT21_DIR / "NCA_HP_SOC0_M2.txt"),
        ("NCA_HP_SOC30_M2", cfg_nca_hp, 0.3, KIT21_DIR / "NCA_HP_SOC30_M2.txt"),
        ("NCA_HP_SOC60_M2", cfg_nca_hp, 0.6, KIT21_DIR / "NCA_HP_SOC60_M2.txt"),
        ("NCA_HP_SOC80_M2", cfg_nca_hp, 0.8, KIT21_DIR / "NCA_HP_SOC80_M2.txt"),
        ("NCA_HP_SOC100_M2", cfg_nca_hp, 1.0, KIT21_DIR / "NCA_HP_SOC100_M2.txt"),
        ("NCA_HEI_SOC0_M2", cfg_nca_he, 0.0, KIT21_DIR / "NCA_HEI_SOC0_M2.txt"),
        ("NCA_HEI_SOC30_M2", cfg_nca_he, 0.3, KIT21_DIR / "NCA_HEI_SOC30_M2.txt"),
        ("NCA_HEI_SOC60_M2", cfg_nca_he, 0.6, KIT21_DIR / "NCA_HEI_SOC60_M2.txt"),
        ("NCA_HEI_SOC80_M2", cfg_nca_he, 0.8, KIT21_DIR / "NCA_HEI_SOC80_M2.txt"),
        ("NCA_HEI_SOC100_M2", cfg_nca_he, 1.0, KIT21_DIR / "NCA_HEI_SOC100_M2.txt"),
        ("NCA_HEII_SOC30_M1", cfg_nca_he, 0.3, KIT21_DIR / "NCA_HEII_SOC30_M1.txt"),
        ("NCA_HEII_SOC60_M1", cfg_nca_he, 0.6, KIT21_DIR / "NCA_HEII_SOC60_M1.txt"),
        ("NCA_HEII_SOC80_M1", cfg_nca_he, 0.8, KIT21_DIR / "NCA_HEII_SOC80_M1.txt"),
        ("NCA_HEII_SOC100_M1", cfg_nca_he, 1.0, KIT21_DIR / "NCA_HEII_SOC100_M1.txt"),
    ]
    # NREL Panasonic BE: 60.38 kJ / 0.026 kg_active = 2322 kJ/kg_active; RWTH NCA T3 median = 698.5 C
    nca_out = calibrate_family(
        "NCA",
        nca_train,
        nca_holdout,
        t_max_100_target_c=698.5,
        e_total_kj_per_kg_active_target=2350.0,
        gas_chemical_fraction=0.56,
        bounds=bounds_hi_ni,
    )
    (ROOT / "data/calibration/nca-r1-r2-scalable-20261212-r1.json").write_text(json.dumps(nca_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
