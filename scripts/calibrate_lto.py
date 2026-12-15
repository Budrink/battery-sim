#!/usr/bin/env python3
"""
Calibrate Toshiba SCiB 23 Ah LTO (Lithium Titanate Oxide) donor model:
  1. Electrical 1-RC + R(SOC) + OCV(SOC):
     - Source: Leibniz University Hannover dataset (Wiegelmann 2024, 10.5281/zenodo.14214783)
     - Train cell: SCiB-23Ah-01 (OCV C/20 + PowerTemperatureTest CP_dis up to -259 W / -100 A + 60-min Wait)
     - Independent holdout cell: SCiB-23Ah-02 (blind evaluation of voltage RMSE & R_DC)
     - Temperature slope: Toshiba SCiB 23 Ah datasheet / standard LTO mild cold slope (-0.022 /K)
       disclosed explicitly because Hannover SCiB CSV runs at 25 C ambient (T_cell 25..33 C).
  2. Thermal runaway R1/R2 law (conservative LTO family):
     - Anchored to RWTH Global TR DB LTO records (Zheng 2018 Toshiba LCO/LTO T1=114 C T3=218 C ml=20.4%;
       Huang 2016 NMC111/LTO T3=466-494 C ml=20.9-28.9%; Kvasha 2018 NCA/LTO T1=111 C T2=194 C T3=501 C;
       0% SOC no runaway) and Toshiba SCiB 23 Ah geometry/mass (550 g, 23 Ah, 2.3 V, 96 Wh/kg).
"""
import json
import math
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path("/home/konstantin/work/battery-sim")
HZ_ZIP = ROOT / "data/experiments/hannover-scib-23ah-lto-2025/raw/battery_performance_characterization_data.zip"
OUT_JSON = ROOT / "data/calibration/lto-scib-23ah-20261212-r1.json"
R_GAS = 8.31446261815324


def parse_ts(s: str) -> float:
    # Format: DD.MM.YYYY HH:MM:SS.fffffff
    date_part, time_part = s.split(" ")
    d, m, y = map(int, date_part.split("."))
    hms = time_part.split(":")
    hh, mm = int(hms[0]), int(hms[1])
    sec = float(hms[2])
    sec_i = int(sec)
    us = int(round((sec - sec_i) * 1e6))
    if us >= 1000000:
        us = 999999
    return datetime(y, m, d, hh, mm, sec_i, us).timestamp()


def load_ocv_curve(z: zipfile.ZipFile, csv_name: str):
    dis_q, dis_u, dis_i = [], [], []
    chg_q, chg_u, chg_i = [], [], []
    with z.open(csv_name) as f:
        hdr = f.readline().decode("utf-8", errors="replace").strip().split(";")
        i_step = hdr.index("Test step")
        i_I = hdr.index("I[A]")
        i_U = hdr.index("U[V]")
        i_Q = hdr.index("Q[As]")
        step = ""
        for line in f:
            p = line.decode("utf-8", errors="replace").rstrip().split(";")
            if len(p) > i_step and p[i_step]:
                step = p[i_step]
            elif len(p) > i_U and p[i_U]:
                try:
                    q, i_val, u = float(p[i_Q]), float(p[i_I]), float(p[i_U])
                    if "DIS_OCV" in step:
                        dis_q.append(q)
                        dis_u.append(u)
                        dis_i.append(i_val)
                    elif "CHG_OCV" in step:
                        chg_q.append(q)
                        chg_u.append(u)
                        chg_i.append(i_val)
                except ValueError:
                    pass
    dis_q = np.array(dis_q)
    dis_u = np.array(dis_u)
    chg_q = np.array(chg_q)
    chg_u = np.array(chg_u)

    # Normalize SOC from 0 to 1
    q_dis_c = dis_q[0] - dis_q[-1]
    soc_dis = np.clip((dis_q - dis_q[-1]) / max(q_dis_c, 1.0), 0.0, 1.0)
    # Sort ascending SOC
    idx_d = np.argsort(soc_dis)
    soc_dis, dis_u = soc_dis[idx_d], dis_u[idx_d]

    q_chg_c = chg_q[-1] - chg_q[0]
    soc_chg = np.clip((chg_q - chg_q[0]) / max(q_chg_c, 1.0), 0.0, 1.0)
    idx_c = np.argsort(soc_chg)
    soc_chg, chg_u = soc_chg[idx_c], chg_u[idx_c]

    grid = np.linspace(0.0, 1.0, 201)
    u_d_g = np.interp(grid, soc_dis, dis_u)
    u_c_g = np.interp(grid, soc_chg, chg_u)
    ocv_g = 0.5 * (u_d_g + u_c_g)
    # Nominal voltage = energy-averaged OCV across 0..100% SOC
    u_nom = float(np.trapezoid(ocv_g, grid) if hasattr(np, "trapezoid") else np.trapz(ocv_g, grid))
    return {
        "q_dis_ah": float(q_dis_c / 3600.0),
        "q_chg_ah": float(q_chg_c / 3600.0),
        "u_nom_v": u_nom,
        "soc_grid": grid,
        "ocv_grid": ocv_g,
        "hysteresis_mid_mv": float((u_c_g[100] - u_d_g[100]) * 1000.0),
    }


def extract_cp_blocks(z: zipfile.ZipFile, csv_name: str, q_nom_c: float, soc_grid: np.ndarray, ocv_grid: np.ndarray, max_blocks: int = 24):
    """
    Extract representative constant-power discharge + post-discharge relaxation blocks
    spanning low-rate (-25 W) to high-rate (-240 W / -100 A).
    """
    blocks = []
    with z.open(csv_name) as f:
        hdr = f.readline().decode("utf-8", errors="replace").strip().split(";")
        i_t = 0
        i_step = hdr.index("Test step")
        i_I = hdr.index("I[A]")
        i_U = hdr.index("U[V]")
        i_Q = hdr.index("Q[As]")
        i_P = hdr.index("P[W]")
        i_t1 = [j for j, h in enumerate(hdr) if h.startswith("T_1")][0]

        step = ""
        in_block = False
        cur = []
        last_rest_u = None
        last_rest_i = 0.0
        for line in f:
            p = line.decode("utf-8", errors="replace").rstrip().split(";")
            if len(p) > i_step and p[i_step]:
                new_step = p[i_step]
                if "CP_dis" in new_step:
                    if cur:
                        blocks.append(cur)
                        cur = []
                    in_block = True
                    if last_rest_u is not None:
                        cur.append(("REST_PRE", last_rest_u, last_rest_i))
                elif in_block and ("CCCV" in new_step or "Climate" in new_step):
                    if cur:
                        blocks.append(cur)
                        cur = []
                    in_block = False
                step = new_step
            elif len(p) > i_U and p[i_U]:
                try:
                    u = float(p[i_U])
                    i_val = float(p[i_I])
                except ValueError:
                    continue
                if "Wait" in step and not in_block:
                    last_rest_u = u
                    last_rest_i = i_val
                elif in_block:
                    try:
                        t_s = parse_ts(p[i_t])
                        q_as = float(p[i_Q])
                        p_w = float(p[i_P])
                        t_c = float(p[i_t1]) if p[i_t1] else 25.0
                        cur.append((t_s, i_val, u, q_as, p_w, t_c, "CP_dis" in step))
                    except ValueError:
                        pass
        if cur:
            blocks.append(cur)

    # Filter to full-charge-start blocks (pre-rest U >= 2.60 V) with clean discharge + relaxation
    selected = []
    for blk in blocks:
        u_pre = None
        rows = []
        for item in blk:
            if item[0] == "REST_PRE":
                u_pre = item[1]
            else:
                rows.append(item)
        if len(rows) < 60 or u_pre is None or u_pre < 2.55:
            continue
        dis_rows = [r for r in rows if r[6]]
        wait_rows = [r for r in rows if not r[6]]
        if len(dis_rows) < 25 or len(wait_rows) < 15:
            continue
        p_med = float(np.median([r[4] for r in dis_rows]))
        i_med = float(np.median([r[1] for r in dis_rows]))
        if p_med > -15.0:  # skip tiny 3W 31000-pt block to keep fitting crisp
            continue
        # Subsample cleanly: keep first 20 pts of CP_dis, every k-th mid pt, last 10 pts of CP_dis,
        # and first 40 pts + sparse tail of Wait (total ~160 pts per block)
        def pick(lst, n_head, n_mid, n_tail):
            n = len(lst)
            if n <= n_head + n_mid + n_tail:
                return lst
            head = lst[:n_head]
            tail = lst[-n_tail:] if n_tail > 0 else []
            mid_slice = lst[n_head:n - n_tail if n_tail > 0 else n]
            idx = np.linspace(0, len(mid_slice) - 1, n_mid, dtype=int)
            return head + [mid_slice[j] for j in idx] + tail

        sub = pick(dis_rows, 15, 70, 15) + pick(wait_rows, 35, 35, 5)
        t0 = sub[0][0]
        ts = np.array([r[0] - t0 for r in sub])
        Is = np.array([r[1] for r in sub])
        Us = np.array([r[2] for r in sub])
        Qs = np.array([r[3] for r in sub])
        Ts = np.array([r[5] for r in sub])
        # Infer starting SOC from pre-rest U on OCV curve
        soc0 = float(np.interp(u_pre, ocv_grid, soc_grid))
        socs = np.clip(soc0 + (Qs - Qs[0]) / q_nom_c, 0.0, 1.0)
        # Instantaneous R0 estimate from pre-rest to first loaded sample
        r0_init = abs(u_pre - dis_rows[0][2]) / max(abs(dis_rows[0][1]), 1.0)
        # Turn-off R0 estimate from last loaded sample to first wait sample
        r0_end = abs(wait_rows[0][2] - dis_rows[-1][2]) / max(abs(dis_rows[-1][1]), 1.0)
        selected.append({
            "u_pre": u_pre,
            "soc0": soc0,
            "p_med_w": p_med,
            "i_med_a": i_med,
            "t_med_c": float(np.median(Ts)),
            "r0_init_ohm": r0_init,
            "r0_end_ohm": r0_end,
            "ts": ts,
            "Is": Is,
            "Us": Us,
            "socs": socs,
            "Ts": Ts,
        })
    # Keep well-spread power levels up to max_blocks
    selected.sort(key=lambda b: b["p_med_w"], reverse=True)
    if len(selected) > max_blocks:
        idx = np.linspace(0, len(selected) - 1, max_blocks, dtype=int)
        selected = [selected[j] for j in idx]
    return selected


def simulate_1rc_block(params, blk: dict, soc_grid: np.ndarray, ocv_grid: np.ndarray):
    """
    params = (r_tot_ohm, alpha_rc, tau_s, s00, s05, s10, s20, s80, s100)
    Matches native electrical 1-RC + 7-knot soc_log_response (with knot 0.50 fixed at 0.0).
    """
    r_tot = params[0]
    alpha = params[1]
    tau = params[2]
    soc_knots = np.array([0.0, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0])
    soc_logs = np.array([params[3], params[4], params[5], params[6], 0.0, params[7], params[8]])

    ts = blk["ts"]
    Is = blk["Is"]
    socs = blk["socs"]
    Ts = blk["Ts"]
    ocvs = np.interp(socs, soc_grid, ocv_grid)

    # Mild LTO temperature slope around 25 C (-0.022 / K)
    t_slope = -0.022
    u_sim = np.empty_like(ts)
    v_rc = 0.0
    for k in range(len(ts)):
        dt = ts[k] - ts[k - 1] if k > 0 else 0.0
        log_mult = float(np.interp(socs[k], soc_knots, soc_logs)) + t_slope * ((Ts[k] + 273.15) - 298.15)
        r_eff = r_tot * math.exp(max(-3.0, min(3.0, log_mult)))
        r0 = r_eff * (1.0 - alpha)
        r1 = r_eff * alpha
        if k > 0 and dt > 0.0:
            ex = math.exp(-dt / max(tau, 0.5))
            v_rc = v_rc * ex + (Is[k - 1] * r1) * (1.0 - ex)
        u_sim[k] = ocvs[k] + Is[k] * r0 + v_rc
    return u_sim


def calibrate_electrical():
    with zipfile.ZipFile(HZ_ZIP) as z:
        ocv1 = load_ocv_curve(z, "test reports/Report_SCiB-23Ah-01_BT1_MCU1_2023-04-18_12.51.28.csv")
        ocv2 = load_ocv_curve(z, "test reports/Report_SCiB-23Ah-02_BT1_MCU2_2023-04-18_12.51.29.csv")
        q_nom_c = ocv1["q_dis_ah"] * 3600.0
        print(f"SCiB-23Ah-01 OCV: Q_dis={ocv1['q_dis_ah']:.3f} Ah, U_nom={ocv1['u_nom_v']:.4f} V, hyst_50={ocv1['hysteresis_mid_mv']:.1f} mV")
        print(f"SCiB-23Ah-02 OCV: Q_dis={ocv2['q_dis_ah']:.3f} Ah, U_nom={ocv2['u_nom_v']:.4f} V, hyst_50={ocv2['hysteresis_mid_mv']:.1f} mV")

        train_blks = extract_cp_blocks(
            z, "test reports/Report_SCiB-23Ah-01_BT1_MCU1_2023-07-25_10.02.56.csv",
            q_nom_c, ocv1["soc_grid"], ocv1["ocv_grid"], max_blocks=16
        )
        holdout_blks = extract_cp_blocks(
            z, "test reports/Report_SCiB-23Ah-02_BT1_MCU2_2023-07-25_10.02.57.csv",
            ocv2["q_dis_ah"] * 3600.0, ocv1["soc_grid"], ocv1["ocv_grid"], max_blocks=16
        )

    print(f"Extracted train blocks (SCiB-01): {len(train_blks)}, power [{min(b['p_med_w'] for b in train_blks):.1f}, {max(b['p_med_w'] for b in train_blks):.1f}] W")
    print(f"Extracted holdout blocks (SCiB-02): {len(holdout_blks)}, power [{min(b['p_med_w'] for b in holdout_blks):.1f}, {max(b['p_med_w'] for b in holdout_blks):.1f}] W")
    r0_emp = float(np.median([b["r0_init_ohm"] for b in train_blks]))
    print(f"Empirical instant R0_init median: {r0_emp*1000:.3f} mOhm")

    def loss_fn(x):
        # Smoothness regularization on soc_log knots to prevent overfitting
        sq_err = 0.0
        n_tot = 0
        for blk in train_blks:
            u_sim = simulate_1rc_block(x, blk, ocv1["soc_grid"], ocv1["ocv_grid"])
            err = u_sim - blk["Us"]
            sq_err += float(np.sum(err * err))
            n_tot += len(err)
        rmse_v = math.sqrt(sq_err / max(n_tot, 1))
        reg = 0.002 * (x[3] ** 2 + x[4] ** 2 + x[5] ** 2 + x[6] ** 2 + x[7] ** 2 + x[8] ** 2)
        return rmse_v * 1000.0 + reg  # in mV

    bounds = [
        (0.0008, 0.0035),  # r_tot_ohm at 50% SOC (Toshiba SCiB 23Ah ~1.5-2.0 mOhm DCIR)
        (0.20, 0.78),      # alpha_rc (R0 ~0.56 mOhm, R1 ~1.2 mOhm -> alpha ~0.68)
        (1.0, 45.0),       # tau_s (fast LTO diffusion ~2-5 s)
        (0.0, 2.8),        # soc 0.0 (sharp low-SOC knee)
        (0.0, 2.4),        # soc 0.05
        (0.0, 1.8),        # soc 0.1
        (-0.3, 0.8),       # soc 0.2
        (-0.5, 0.4),       # soc 0.8
        (-0.5, 0.6),       # soc 1.0
    ]
    res_de = differential_evolution(loss_fn, bounds, seed=20261212, maxiter=25, popsize=6, tol=1e-3, polish=False)
    res_nm = minimize(loss_fn, res_de.x, method="Nelder-Mead", options={"maxiter": 400})
    x = np.clip(res_nm.x, [b[0] for b in bounds], [b[1] for b in bounds])

    def eval_blocks(blks):
        rmses = []
        all_err = []
        op_err = []
        for blk in blks:
            u_sim = simulate_1rc_block(x, blk, ocv1["soc_grid"], ocv1["ocv_grid"])
            err = u_sim - blk["Us"]
            rmses.append(float(np.sqrt(np.mean(err * err)) * 1000.0))
            all_err.append(err)
            mask = blk["socs"] >= 0.12
            if np.any(mask):
                op_err.append(err[mask])
        cat = np.concatenate(all_err)
        cat_op = np.concatenate(op_err) if op_err else cat
        return {
            "n_blocks": len(blks),
            "overall_rmse_mv": float(np.sqrt(np.mean(cat * cat)) * 1000.0),
            "operating_soc12_100_rmse_mv": float(np.sqrt(np.mean(cat_op * cat_op)) * 1000.0),
            "median_block_rmse_mv": float(np.median(rmses)),
            "max_block_rmse_mv": float(np.max(rmses)),
        }

    tr_ev = eval_blocks(train_blks)
    ho_ev = eval_blocks(holdout_blks)
    print(f"LTO 1-RC fit: R_DC={x[0]*1000:.3f} mOhm (R0={x[0]*(1-x[1])*1000:.3f}, R1={x[0]*x[1]*1000:.3f}), alpha={x[1]:.4f}, tau={x[2]:.2f} s")
    print(f"  Train (SCiB-01): overall RMSE = {tr_ev['overall_rmse_mv']:.2f} mV, SOC>=12% RMSE = {tr_ev['operating_soc12_100_rmse_mv']:.2f} mV")
    print(f"  Holdout (SCiB-02): overall RMSE = {ho_ev['overall_rmse_mv']:.2f} mV, SOC>=12% RMSE = {ho_ev['operating_soc12_100_rmse_mv']:.2f} mV")

    return {
        "q_nom_ah": 23.0,
        "q_measured_c20_ah": ocv1["q_dis_ah"],
        "u_nom_v": ocv1["u_nom_v"],
        "resistance_ohm": float(x[0]),
        "r0_ohm": float(x[0] * (1.0 - x[1])),
        "r1_ohm": float(x[0] * x[1]),
        "polarization_resistance_fraction": float(x[1]),
        "polarization_tau_s": float(x[2]),
        "reference_temperature_k": 298.15,
        "temperature_log_slope_per_k": -0.022,
        "soc_log_response": [
            [0.0, float(x[3])],
            [0.05, float(x[4])],
            [0.1, float(x[5])],
            [0.2, float(x[6])],
            [0.5, 0.0],
            [0.8, float(x[7])],
            [1.0, float(x[8])],
        ],
        "train_eval": tr_ev,
        "holdout_eval": ho_ev,
    }


def arrhenius(k_ref: float, ea: float, t_ref: float, T: float) -> float:
    arg = ea / R_GAS * (1.0 / t_ref - 1.0 / T)
    return k_ref * math.exp(max(-80.0, min(80.0, arg)))


def simulate_lto_arc(params, cell_cfg: dict, soc: float, T0_k: float = 323.15):
    k1 = 10.0 ** params[0]
    ea1 = params[1] * 1000.0
    k2 = 10.0 ** params[2]
    ea2 = params[3] * 1000.0
    q_net = params[4] * 1000.0
    py = params[5]
    gcf = cell_cfg["gas_chemical_fraction"]
    t1_ref, t2_ref = 430.0, 480.0

    m0 = cell_cfg["m_active_kg"]
    q_chg = cell_cfg["e_elec_j"] / m0
    C_eff = cell_cfg["c_cell_j_k"]

    reactant = m0 * (1.0 - soc)
    healthy_chg = m0 * soc
    prec = 0.0
    prec_chg_j = 0.0
    T = T0_k
    t = 0.0
    Ts = [T]
    rates = [0.0]

    hws_ramp_ks = 0.25 / 60.0
    hws_detect_ks = 0.02 / 60.0
    hws_cap_k = 310.0 + 273.15

    for _ in range(1800):
        if t >= 200000.0 or T >= 1200.0:
            break
        r1 = arrhenius(k1, ea1, t1_ref, T)
        r2 = arrhenius(k2, ea2, t2_ref, T)
        e_r2_rate = (q_net * r2 * prec + r2 * prec_chg_j) * (1.0 - gcf)
        dT_dt_chem = e_r2_rate / C_eff
        ext_rate = hws_ramp_ks if (dT_dt_chem < hws_detect_ks and T < hws_cap_k) else 0.0
        dt = min(
            3.0 / max(abs(dT_dt_chem + ext_rate), 1e-4),
            0.25 / max(r1, 1e-9),
            0.25 / max(r2, 1e-9),
            300.0,
        )
        dt = max(dt, 1e-4)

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
        dT_chem = q_gen / C_eff
        T += dT_chem + ext_rate * dt
        t += dt
        Ts.append(T)
        rates.append(dT_chem / dt)
        if T >= hws_cap_k and dT_chem / dt < 1e-4 and (reactant + healthy_chg + prec) < 0.05 * m0:
            break

    Tc = np.array(Ts) - 273.15
    rcm = np.array(rates) * 60.0
    def at(thr):
        idx = np.where(rcm >= thr)[0]
        return float(Tc[idx[0]]) if len(idx) else None
    return {
        "T1_002": at(0.02),
        "T_1": at(1.0),
        "T2_10": at(10.0),
        "T_max": float(np.max(Tc)),
        "max_rate_cm": float(np.max(rcm)),
    }


def calibrate_thermal():
    # Toshiba SCiB 23 Ah prismatic: 550 g, 23 Ah, 2.3 V -> 52.9 Wh = 190.44 kJ, Cp ~1100 J/kgK -> C_cell ~605 J/K
    # Aluminum can ~15% -> m_contents ~0.4675 kg, m_active = 0.65 * 0.4675 = 0.3039 kg
    cell_cfg = {
        "m_cell_kg": 0.550,
        "m_active_kg": 0.3039,
        "e_elec_j": 23.0 * 2.31 * 3600.0,
        "c_cell_j_k": 0.550 * 1100.0,
        "gas_chemical_fraction": 0.52,
    }

    # Anchored to RWTH LTO records:
    #   T1 ~115-135 C (no graphite SEI breakdown -> slightly higher onset than graphite NMC)
    #   T2 ~210-225 C (gentle runaway only at 100% SOC)
    #   T_max ~435 C (median of RWTH NMC111/LTO 466-494 C, LMO/LTO 389 C, Toshiba 218-480 C)
    #   50% SOC: mild T_max ~360 C; 0% SOC: completely benign (no runaway, max_rate < 10 C/min)
    def obj(x):
        m100 = simulate_lto_arc(x, cell_cfg, 1.0)
        m50 = simulate_lto_arc(x, cell_cfg, 0.5)
        m0 = simulate_lto_arc(x, cell_cfg, 0.0)
        loss = 0.0
        if m100["T1_002"] is None:
            loss += 180.0 ** 2
        else:
            loss += 1.5 * (m100["T1_002"] - 120.0) ** 2
        if m100["T2_10"] is None:
            loss += 3.0 * 200.0 ** 2
        else:
            loss += 3.0 * (m100["T2_10"] - 215.0) ** 2
        # LTO runaway is genuinely milder than NMC/NCA (peak rate ~40-300 C/min, not 5000 C/min)
        if m100["max_rate_cm"] < 30.0:
            loss += 100.0 * (math.log10(30.0 / max(m100["max_rate_cm"], 0.1))) ** 2
        elif m100["max_rate_cm"] > 400.0:
            loss += 50.0 * (math.log10(m100["max_rate_cm"] / 400.0)) ** 2
        loss += 2.5 * (m100["T_max"] - 445.0) ** 2
        loss += 1.0 * (m50["T_max"] - 375.0) ** 2
        if m0["max_rate_cm"] > 10.0:
            loss += 100.0 * (math.log10(m0["max_rate_cm"] / 10.0)) ** 2
        if m0["T_max"] > 350.0:
            loss += 2.0 * (m0["T_max"] - 350.0) ** 2
        return float(loss)

    bounds = [
        (-5.5, -2.5),   # log10(k1)
        (70.0, 125.0),  # Ea1 kJ/mol
        (-3.5, -0.5),   # log10(k2)
        (80.0, 155.0),  # Ea2 kJ/mol
        (180.0, 650.0), # net_heat kJ/kg active (low chemical enthalpy of LTO!)
        (0.45, 0.75),   # precursor_yield
    ]
    res_de = differential_evolution(obj, bounds, seed=20261212, maxiter=30, popsize=7, tol=1e-3, polish=False)
    res_nm = minimize(obj, res_de.x, method="Nelder-Mead", options={"maxiter": 300})
    x = np.clip(res_nm.x, [b[0] for b in bounds], [b[1] for b in bounds])

    eval_soc = {f"soc_{int(s*100)}": simulate_lto_arc(x, cell_cfg, s) for s in (1.0, 0.5, 0.0)}
    e_tot_kj_kg = (cell_cfg["m_active_kg"] * x[5] * x[4] + cell_cfg["e_elec_j"] / 1000.0) / cell_cfg["m_cell_kg"]
    print(f"LTO R1/R2 fit: k1={10**x[0]:.3e} Ea1={x[1]:.1f} k2={10**x[2]:.3e} Ea2={x[3]:.1f} Q={x[4]:.1f} kJ/kg py={x[5]:.4f} E_tot={e_tot_kj_kg:.0f} kJ/kg_cell")
    for k, v in eval_soc.items():
        print(f"  {k}: T1={v['T1_002']} T_1={v['T_1']} T2_10={v['T2_10']} Tmax={v['T_max']:.1f} C maxRate={v['max_rate_cm']:.1f} C/m")

    return {
        "degradation_rate_per_s": float(10.0 ** x[0]),
        "degradation_reference_k": 430.0,
        "degradation_activation_j_per_mol": float(x[1] * 1000.0),
        "reaction_rate_per_s": float(10.0 ** x[2]),
        "reaction_reference_k": 480.0,
        "reaction_activation_j_per_mol": float(x[3] * 1000.0),
        "net_heat_j_per_kg": float(x[4] * 1000.0),
        "precursor_yield": float(x[5]),
        "gas_chemical_fraction": 0.52,
        "total_specific_energy_100soc_kj_per_kg_cell": float(e_tot_kj_kg),
        "soc_evaluation": eval_soc,
    }


def main():
    print("=== 1. Calibrating Toshiba SCiB 23Ah LTO electrical 1-RC ===")
    elec = calibrate_electrical()
    print("\n=== 2. Calibrating LTO thermal runaway R1/R2 ===")
    therm = calibrate_thermal()

    payload = {
        "schema": "battery-sim.calibration.lto-scib-23ah.v1",
        "date": "2026-12-12",
        "sources": [
            "data/experiments/hannover-scib-23ah-lto-2025/source-manifest.json",
            "data/experiments/rwth-tr-database-2026/source-manifest.json",
        ],
        "qualification_note": (
            "Electrical 1-RC + R(SOC) + OCV model is directly calibrated on Toshiba SCiB-23Ah-01 and "
            "blindly validated on independent SCiB-23Ah-02 (Hannover 2024, 10.5281/zenodo.14214783). "
            "Temperature slope (-0.022/K) and LTO R1/R2 thermal runaway law are literature-anchored "
            "(RWTH Global TR DB LTO records: Zheng 2018, Huang 2016, Kvasha 2018, Barone 2021) "
            "so preset status is honestly disclosed as 'mixed'."
        ),
        "electrical": elec,
        "thermal_abuse": therm,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
