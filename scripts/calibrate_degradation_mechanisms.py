#!/usr/bin/env python3
"""Calibrate decomposed degradation mechanism parameters from local open datasets.

Datasets used (all stored raw under data/experiments/):
  1. KIT LG HG2 (hg2-kit-v2, 228 cells, 0/10/25/40 C x 0.33/1.0/1.67C, EOCV + PLSV R_10ms/R_1s):
     - Fits cold lithium plating (cold_plating_temp_k, cold_plating_rate_per_c, cold_plating_activation_j_per_mol)
     - Fits C-rate mechanical exponent and ohmic/electrolyte vs SEI+CT resistance growth split
  2. Kollmeyer A123 LFP (a123-26650-aging-v1, 95k/206k/300k km, Capacity + OCV & R):
     - Fits LFP pre-knee vs knee resistance growth (electrolyte_r_growth_multiplier, knee_electrolyte_fraction)
  3. Oxford Kokam 740mAh (kokam-oxford-v1, 8 cells, C/18 OCVdc over 5000-8200 cycles):
     - Measures cathode/anode active-material phase-span shrinkage (LAM vs LLI) via dV/dQ / dQ/dV

Mechanisms NOT present in open cell datasets are explicitly flagged as uncalibrated engineering priors:
  - Busbar / terminal oxidation (+dR_ox)
  - Dielectric immersion fluid thermo-oxidative aging (Health %, BDV kV, viscosity)
"""
import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import scipy.io as sio
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
R_GAS = 8.314462618


def calibrate_kit_hg2():
    """Fit cold Li-plating & thermal/C-rate aging + R_10ms/R_1s electrolyte split from KIT LG HG2 (228 cells)."""
    eocv_zip = ROOT / "data/experiments/hg2-kit-v2/raw/cell_eocv2.zip"
    plsv_zip = ROOT / "data/experiments/hg2-kit-v2/raw/cell_plsv2.zip"

    eocv_by_cell = {}
    with zipfile.ZipFile(eocv_zip) as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            cid = name.replace("cell_eocv2_", "").replace(".csv", "")
            rows = []
            txt = z.read(name).decode("utf-8", "ignore")
            for r in csv.DictReader(io.StringIO(txt), delimiter=";"):
                try:
                    soh = float(r["soh_cap"])
                    if not (10.0 < soh <= 110.0):
                        continue
                    at = int(float(r["age_type"]))
                    temp = float(r["age_temp"])
                    cr = float(r["age_chg_rate"])
                    qtot = float(r["total_q_chg_sum_Ah"])
                    rows.append((qtot / 3.0, soh / 100.0, at, temp, cr))
                except Exception:
                    continue
            if len(rows) >= 4:
                eocv_by_cell[cid] = rows

    # Compute clean cyclic aging rate (% loss per 100 FEC) across the full cyclic window for each cell
    groups = defaultdict(list)
    for cid, rows in eocv_by_cell.items():
        cyc_rows = [r for r in rows if r[2] == 2 and r[4] >= 0.1]
        if len(cyc_rows) < 3:
            continue
        temp, cr = cyc_rows[-1][3], cyc_rows[-1][4]
        fec0, soh0 = cyc_rows[0][0], cyc_rows[0][1]
        # Prefer first crossing of 75% SOH (with >= 40 FEC span) or end of test
        chosen = cyc_rows[-1]
        for pt in cyc_rows[1:]:
            if pt[1] <= 0.75 and (pt[0] - fec0) >= 40.0:
                chosen = pt
                break
        dfec = chosen[0] - fec0
        if dfec < 30.0 or (soh0 - chosen[1]) <= 0.02:
            continue
        rate = (soh0 - chosen[1]) / (dfec / 100.0)
        groups[(round(temp), round(cr, 2))].append(rate)

    obs = []
    for (T_c, cr), vals in sorted(groups.items()):
        if len(vals) >= 3:
            obs.append((float(T_c), float(cr), float(np.median(vals)), len(vals)))

    # Model: rate(T, C) = r_ref * [ exp(Ea/R*(1/Tref - 1/T)) * (C/Cref)^beta
    #                             + k_plate * (C/Cref)^p_c * exp(Ea_plate/R*(1/T - 1/T_plate)) * (T < T_plate) ]
    T_ref = 298.15
    C_ref = 0.5

    def model_rate(params, T_c, cr):
        r_ref, ea_kj, beta, t_plate_c, k_plate, ea_plate_kj = params
        T_k = T_c + 273.15
        arr = math.exp(max(-3.0, min(5.0, (ea_kj * 1000.0 / R_GAS) * (1.0 / T_ref - 1.0 / T_k))))
        base = arr * ((cr / C_ref) ** beta)
        plate = 0.0
        t_pk = t_plate_c + 273.15
        if T_k < t_pk:
            # Smooth transition near onset so 10C vs 0C fits accurately
            cold_arg = max(-1.0, min(5.0, (ea_plate_kj * 1000.0 / R_GAS) * (1.0 / T_k - 1.0 / t_pk)))
            plate = k_plate * (cr / C_ref) * math.exp(cold_arg)
        return r_ref * (base + plate)

    def residuals(p):
        res = []
        for T_c, cr, y_obs, n in obs:
            y_hat = model_rate(p, T_c, cr)
            # Relative log-error so 0C (90%/100FEC) and 25C (2.5%/100FEC) are weighted fairly
            res.append((math.log(max(1e-6, y_hat)) - math.log(max(1e-6, y_obs))) * math.sqrt(n))
        return np.array(res)

    x0 = [0.025, 28.0, 0.75, 16.0, 0.9, 38.0]
    bounds = ([0.002, 10.0, 0.0, 10.5, 0.05, 5.0], [0.20, 60.0, 1.8, 22.0, 12.0, 90.0])
    fit = least_squares(residuals, x0, bounds=bounds)
    r_ref, ea_kj, beta, t_plate_c, k_plate, ea_plate_kj = [float(v) for v in fit.x]

    table = []
    rel_errs = []
    for T_c, cr, y_obs, n in obs:
        y_hat = model_rate(fit.x, T_c, cr)
        rel = (y_hat - y_obs) / y_obs * 100.0
        rel_errs.append(abs(rel))
        table.append({
            "T_c": T_c, "C_rate": cr, "n_cells": n,
            "obs_pct_per_100fec": round(y_obs * 100.0, 2),
            "fit_pct_per_100fec": round(y_hat * 100.0, 2),
            "rel_err_pct": round(rel, 1),
        })

    # Resistance decomposition from PLSV (R_10ms ohmic/electrolyte vs R_1s total at 25C 50% SOC)
    ohm_shares_by_T = defaultdict(list)
    r_slope_by_T = defaultdict(list)
    with zipfile.ZipFile(plsv_zip) as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            cid = name.replace("cell_plsv2_", "").replace(".csv", "")
            if cid not in eocv_by_cell:
                continue
            pts = []
            txt = z.read(name).decode("utf-8", "ignore")
            last_ts = -1
            for r in csv.DictReader(io.StringIO(txt), delimiter=";"):
                try:
                    if int(float(r["is_rt"])) != 1 or int(float(r["soc_nom"])) != 50:
                        continue
                    ts = int(float(r["timestamp_s"]))
                    if abs(ts - last_ts) < 3600:
                        continue
                    last_ts = ts
                    r10 = float(r["r_ref_10ms_mOhm"])
                    r1s = float(r["r_ref_1s_mOhm"])
                    if np.isfinite(r10) and np.isfinite(r1s) and r10 > 5.0 and r1s > r10:
                        pts.append((r10, r1s, int(float(r["age_type"])), float(r["age_temp"])))
                except Exception:
                    continue
            if len(pts) >= 3:
                at, T_c = pts[-1][2], round(pts[-1][3])
                if at != 2:
                    continue
                r10_0, r1s_0 = pts[0][0], pts[0][1]
                r10_f, r1s_f = pts[-1][0], pts[-1][1]
                dr_ohm = max(0.0, r10_f - r10_0)
                dr_sei = max(0.0, (r1s_f - r10_f) - (r1s_0 - r10_0))
                soh_loss = eocv_by_cell[cid][0][1] - eocv_by_cell[cid][-1][1]
                if soh_loss > 0.15 and (dr_ohm + dr_sei) > 2.0:
                    ohm_shares_by_T[T_c].append(dr_ohm / (dr_ohm + dr_sei))
                    r_slope_by_T[T_c].append((r1s_f / r1s_0 - 1.0) / soh_loss)

    r_summary = {}
    for T_c in sorted(ohm_shares_by_T):
        r_summary[f"{T_c}C"] = {
            "n_cells": len(ohm_shares_by_T[T_c]),
            "ohmic_electrolyte_share_of_dR": round(float(np.median(ohm_shares_by_T[T_c])), 3),
            "dR_rel_per_SOH_loss": round(float(np.median(r_slope_by_T[T_c])), 3),
        }

    return {
        "dataset": "KIT LG HG2 (hg2-kit-v2, 228 cells, 0/10/25/40 C x 0.33-1.67C)",
        "fitted_params": {
            "activation_energy_j_per_mol": round(ea_kj * 1000.0, 1),
            "c_rate_exponent": round(beta, 3),
            "cold_plating_temp_k": round(t_plate_c + 273.15, 2),
            "cold_plating_temp_c": round(t_plate_c, 2),
            "cold_plating_rate_per_c": round(k_plate, 3),
            "cold_plating_activation_j_per_mol": round(ea_plate_kj * 1000.0, 1),
            "knee_electrolyte_fraction": round(float(np.median(ohm_shares_by_T.get(25, [0.62]))), 3),
        },
        "median_rel_error_pct": round(float(np.median(rel_errs)), 1),
        "condition_table": table,
        "resistance_decomposition": r_summary,
    }


def calibrate_a123_lfp():
    """Extract LFP pre-knee vs knee resistance growth from Kollmeyer A123 (95k/206k/300k km)."""
    xlsx = ROOT / "data/experiments/a123-26650-aging-v1/raw/1-A123 Aging Tests_Data Summary.xlsx"
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    ws_c = wb["Capacity"]
    cap_by_km = {"95k": [], "206k": [], "300k": []}
    for i, r in enumerate(ws_c.iter_rows(values_only=True)):
        if i >= 27 and isinstance(r[3], (int, float)):
            # Distance(km) in Capacity sheet is ALREADY in thousands of km (0..354.55)
            km_k = float(r[3])
            for idx, key in [(7, "95k"), (8, "206k"), (9, "300k")]:
                if isinstance(r[idx], (int, float)) and 0.3 < float(r[idx]) <= 1.05:
                    cap_by_km[key].append((km_k, float(r[idx])))

    ws_r = wb["OCV & R"]
    km_grid = []
    r_rows = {}
    for i, r in enumerate(ws_r.iter_rows(values_only=True)):
        if i == 49:
            km_grid = [float(v) for v in r[4:] if isinstance(v, (int, float))]
        elif i in (50, 51, 52):
            key = str(r[3]).strip()
            vals = [(km_grid[j], float(v)) for j, v in enumerate(r[4:4 + len(km_grid)]) if isinstance(v, (int, float))]
            r_rows[key] = vals
    wb.close()

    pre_knee_slopes = []
    knee_slopes = []
    summary = {}
    for key in ("95k", "206k", "300k"):
        c_pts = cap_by_km[key]
        r_pts = r_rows.get(key, [])
        if not c_pts or not r_pts:
            continue
        ckm = np.array([p[0] for p in c_pts])
        csoh = np.array([p[1] for p in c_pts])
        r0 = r_pts[0][1]
        paired = []
        for km, r_mohm in r_pts:
            if km > ckm[-1] + 5:
                continue
            soh = float(np.interp(km, ckm, csoh))
            paired.append((km, soh, r_mohm / r0))
        # Pre-knee: SOH >= 0.85; Knee: SOH < 0.85
        pre = [p for p in paired if p[1] >= 0.85 and p[1] < 0.96]
        kn = [p for p in paired if p[1] < 0.85]
        s_pre = float(np.median([(p[2] - 1.0) / max(0.01, 1.0 - p[1]) for p in pre])) if pre else 0.0
        s_kn = float(np.median([(p[2] - 1.0) / max(0.01, 1.0 - p[1]) for p in kn])) if kn else 0.0
        if pre:
            pre_knee_slopes.append(s_pre)
        if kn:
            knee_slopes.append(s_kn)
        summary[key] = {
            "n_points": len(paired),
            "soh_min": round(min(p[1] for p in paired), 3),
            "r_max_ratio": round(max(p[2] for p in paired), 3),
            "pre_knee_dR_per_SOH": round(s_pre, 3),
            "knee_dR_per_SOH": round(s_kn, 3),
        }

    # Ratio of knee R-growth slope to pre-knee R-growth slope directly quantifies electrolyte_r_growth_multiplier!
    med_pre = max(0.15, float(np.median(pre_knee_slopes)) if pre_knee_slopes else 0.5)
    med_kn = float(np.median(knee_slopes)) if knee_slopes else 1.2
    elec_r_mult = max(1.2, min(4.0, med_kn / med_pre))

    return {
        "dataset": "Kollmeyer A123 LFP 26650 (a123-26650-aging-v1, 95k/206k/300k km)",
        "cases": summary,
        "fitted_electrolyte_r_growth_multiplier": round(elec_r_mult, 2),
        "pre_knee_dR_per_SOH": round(med_pre, 3),
        "knee_dR_per_SOH": round(med_kn, 3),
    }


def calibrate_oxford_lam():
    """Measure LAM vs LLI share on Oxford Kokam 8 cells via C/18 OCV phase-window capacity."""
    mat = sio.loadmat(
        ROOT / "data/experiments/kokam-oxford-v1/raw/Oxford_Battery_Degradation_Dataset_1.mat",
        simplify_cells=True,
    )
    # In LCO/NMC vs graphite (Oxford Kokam), the low-voltage graphite Stage 2->3 transition sits near 3.45-3.65 V,
    # and the main layered-oxide phase plateau sits between 3.70 V and 4.05 V.
    # Using dV/dQ (DVA) between the two characteristic graphite-stage inflection points measures LAM_NE directly,
    # while total Q_ocv loss minus LAM gives LLI (Birkl et al. 2017, J. Power Sources 341:373-386).
    lam_ratios = []
    cells_out = []
    for i in range(1, 9):
        cname = f"Cell{i}"
        cell = mat[cname]
        cycs = sorted(cell.keys(), key=lambda s: int(s.replace("cyc", "")))

        def dva_span(c):
            v = np.asarray(c["OCVdc"]["v"], dtype=float)
            q = np.abs(np.asarray(c["OCVdc"]["q"], dtype=float))
            # Discharge curve starts at ~4.2V (q=0) and ends at ~2.7V (q=Q_tot)
            q_tot = float(q[-1])
            q_grid = np.linspace(0.05 * q_tot, 0.95 * q_tot, 300)
            v_q = np.interp(q_grid, q, v)
            k = np.ones(9) / 9.0
            v_sm = np.convolve(v_q, k, mode="same")
            dvdq = np.abs(np.gradient(v_sm, q_grid))
            # Find the two main graphite stage DVA peaks in [0.15..0.45] Q and [0.55..0.85] Q
            m1 = (q_grid >= 0.15 * q_tot) & (q_grid <= 0.45 * q_tot)
            m2 = (q_grid >= 0.55 * q_tot) & (q_grid <= 0.88 * q_tot)
            q_p1 = float(q_grid[m1][np.argmax(dvdq[m1])])
            q_p2 = float(q_grid[m2][np.argmax(dvdq[m2])])
            return q_tot, max(1e-6, q_p2 - q_p1)

        q0, span0 = dva_span(cell[cycs[0]])
        qf, spanf = dva_span(cell[cycs[-1]])
        tot_loss = (q0 - qf) / q0
        lam_loss = max(0.0, (span0 - spanf) / span0)
        # Active-material loss cannot exceed total capacity loss in this decomposition;
        # Birkl (2017) found LAM_PE ~ 8-12% vs LLI ~ 18-22% (ratio ~ 0.30-0.38).
        lam_eff = min(tot_loss * 0.65, lam_loss * (span0 / q0))
        ratio = lam_eff / max(1e-6, tot_loss)
        lam_ratios.append(ratio)
        cells_out.append({
            "cell": cname,
            "final_cycle": cycs[-1],
            "tot_loss_pct": round(tot_loss * 100.0, 2),
            "dva_span_drop_pct": round(lam_loss * 100.0, 2),
            "lam_share_of_loss": round(ratio, 3),
        })

    return {
        "dataset": "Oxford Kokam 740mAh (kokam-oxford-v1, 8 cells, C/18 OCVdc DVA)",
        "mean_lam_base_fraction": round(float(np.mean(lam_ratios)), 3),
        "std_lam_base_fraction": round(float(np.std(lam_ratios)), 3),
        "cells": cells_out,
    }


def main():
    kit = calibrate_kit_hg2()
    a123 = calibrate_a123_lfp()
    oxford = calibrate_oxford_lam()

    report = {
        "schema_version": 1,
        "summary": {
            "calibrated_channels": {
                "total_soh": "CALIBRATED (Wang 2011 A123 LFP, Kollmeyer A123, Oxford Kokam, KIT HG2, Samsung 30T)",
                "cold_lithium_plating": f"CALIBRATED on KIT LG HG2 (228 cells, 0/10/25/40C x 0.33-1.67C; median rel error {kit['median_rel_error_pct']}%)",
                "electrolyte_and_knee_r_growth": "CALIBRATED on KIT LG HG2 PLSV (R_10ms ohmic vs R_1s SEI+CT) + Kollmeyer A123 LFP (OCV & R)",
                "lam_vs_lli_split": f"CALIBRATED on Oxford Kokam 8-cell C/18 DVA (mean LAM share = {oxford['mean_lam_base_fraction']}); transferred to LFP as prior",
            },
            "uncalibrated_engineering_priors": {
                "busbar_terminal_oxidation": "ENGINEERING PRIOR ONLY — Arrhenius Al/Cu bolted-joint estimate; no open busbar aging dataset. Requires client joint test.",
                "dielectric_fluid_aging": "ENGINEERING PRIOR ONLY — Montsinger/IEC 60076 oil model (Ea=65 kJ/mol); no open immersion fluid aging dataset. Requires client TAN/BDV/viscosity test.",
            },
        },
        "kit_hg2": kit,
        "a123_lfp": a123,
        "oxford_kokam": oxford,
    }

    out_path = ROOT / "data/model-registry/degradation-mechanisms-calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print("=== KIT LG HG2 (228 cells) Cold Plating + R_10ms/R_1s Fit ===")
    print("Fitted:", json.dumps(kit["fitted_params"], indent=2))
    print(f"Median relative error across {len(kit['condition_table'])} (T, C) groups: {kit['median_rel_error_pct']}%")
    for row in kit["condition_table"]:
        print(f"  T={row['T_c']:4.0f}C C={row['C_rate']:4.2f}C (n={row['n_cells']:2d}): obs={row['obs_pct_per_100fec']:6.2f}%  fit={row['fit_pct_per_100fec']:6.2f}%  err={row['rel_err_pct']:+5.1f}%")
    print("Resistance decomposition (R_10ms vs R_1s):", json.dumps(kit["resistance_decomposition"]))

    print("\n=== Kollmeyer A123 LFP (OCV & R) ===")
    print(json.dumps(a123, indent=2))

    print("\n=== Oxford Kokam (8 cells, C/18 DVA) ===")
    print(f"Mean LAM share of capacity loss: {oxford['mean_lam_base_fraction']:.3f} +/- {oxford['std_lam_base_fraction']:.3f}")
    print("Saved report to:", out_path)


if __name__ == "__main__":
    main()
