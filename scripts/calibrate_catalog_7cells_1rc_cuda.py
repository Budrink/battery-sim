#!/usr/bin/env python3
"""1-RC calibration, 2-RC->1-RC reduction, and 3D CUDA verification for the remaining
7 commercial battery presets in `examples/contracts/batteries/`.

Models covered:
1. `panasonic-ncr18650pf` (18650, 2.9 Ah NCA) — exact 1-RC + multi-T (-20..+25 C)
2. `samsung-inr21700-30t` (21700, 3.0 Ah NCA-NMC) — exact 1-RC + multi-T (-10..+40 C)
3. `kokam-slpb533459h4` (Pouch, 0.74 Ah LCO-NMC) — exact 1-RC (40 C)
4. `turnigy-graphene-5000mah-65c` (Pouch, 5.0 Ah) — exact 1-RC + warm multi-T (25..40 C)
5. `panasonic-ncr18650b` (18650, 3.25 Ah NCA) — optimal DC-preserving 1-RC reduction of 2-RC on 2_009 fit, verified on 2_010
6. `a123-anr26650m1-b` (26650, 2.5 Ah LFP) — optimal DC-preserving 1-RC reduction of 2-RC on 95k fit, verified on Cap_1Cb
7. `lg-e66` (EV Pouch, 65 Ah NMC) — optimal DC-preserving 1-RC reduction of 2-RC on 31974_HPPC fit + multi-T (-20..+40 C)

Scientific & split discipline (`AGENTS.md`):
- Never opens sealed `final_validation` splits (`Policy.allow_calibration_read`,
  `oxford.calibration_cells`, `ncr18650b.Source.checked`, `a123` `95k` fit).
- Never modifies `examples/contracts/module-4x4.json` or `fsri30-selfheat-selected-059.json`.
- Verifies every model directly on the real 3D CUDA finite-volume solver
  (`build/dev/battery_sim_thermal_replay`) comparing `preset-v1 (R0-only)` against
  `preset-v2 (1-RC)`.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_hg2_1rc_cuda import compress_linear_profile, rc_linear_trajectory, sha256_file
from scripts.battery_models.a123_electrical import extract as extract_a123
from scripts.battery_models.characterization import first_counter_segment, load as load_mat_trace
from scripts.battery_models.e66 import read as read_e66
from scripts.battery_models.ncr_fresh_response import source_row as load_ncr_rtp_row
from scripts.battery_models.ncr18650b import Source as NcrSource
from scripts.battery_models.oxford import calibration_cells
from scripts.battery_models.oxford_thermal import example as load_oxford_example, read_cell as load_oxford_cell
from scripts.battery_models.splits import Policy
from scripts.battery_models.turnigy import read as read_turnigy
from scripts.export_battery_presets import load_json, median_mid_soc_r0


def run_single_cell_cuda(
    binary: Path,
    preset_model: dict,
    *,
    electrical_override: dict,
    duration_s: float,
    output_interval_s: float,
    initial_k: float,
    bath_k: float,
    bath_h: float,
    current_knots: list[list[float]],
    bath_knots: list[list[float]] | None = None,
    pouch_broad_face_only: bool = False,
    explicit_total_boundary_g: float | None = None,
) -> dict:
    geom = preset_model["geometry"]
    kind = geom["kind"]
    shell = deepcopy(preset_model["shell"])
    wall = float(shell["thickness_m"])

    if kind == "cylinder":
        divisions = [2, 8, 2]
        inner_r, inner_h = [float(x) for x in geom["dimensions_m"]]
        outer_r = inner_r + wall
        outer_h = inner_h + 2.0 * wall
        side_area = 2.0 * math.pi * outer_r * outer_h / 4.0
        cap_area = math.pi * (outer_r ** 2)
        face_areas = {
            "+x": side_area, "-x": side_area, "+y": side_area, "-y": side_area,
            "+z": cap_area, "-z": cap_area,
        }
    else:
        divisions = [6, 2, 2]
        dx, dy, dz = [float(x) for x in geom["dimensions_m"]]
        ox, oy, oz = dx + 2.0 * wall, dy + 2.0 * wall, dz + 2.0 * wall
        broad = oy * oz
        edge_y = ox * oz
        edge_z = ox * oy
        if pouch_broad_face_only:
            face_areas = {"+x": broad, "-x": broad, "+y": 0.0, "-y": 0.0, "+z": 0.0, "-z": 0.0}
        else:
            face_areas = {"+x": broad, "-x": broad, "+y": edge_y, "-y": edge_y, "+z": edge_z, "-z": edge_z}

    boundaries = []
    tot_area = sum(face_areas.values())
    for face, area in face_areas.items():
        if area <= 0.0:
            continue
        if explicit_total_boundary_g is not None:
            g_face = explicit_total_boundary_g * (area / tot_area)
        else:
            g_face = bath_h * area
        b = {
            "id": f"bath:{face}",
            "port_id": f"CELL:case:{face}:outer",
            "temperature_k": float(bath_k),
            "conductance_w_per_k": float(g_face),
        }
        if bath_knots is not None:
            b["temperature_profile"] = bath_knots
        boundaries.append(b)

    thermal = deepcopy(preset_model["contents"]["thermal"])
    thermal.update(
        initial_temperature_k=float(initial_k),
        divisions=divisions,
        internal_heat_transfer="finite_volume",
    )
    shell.update(contents_id="CELL", initial_temperature_k=float(initial_k))

    electrical = deepcopy(electrical_override)
    electrical.pop("nominal_capacity_coulomb", None)
    electrical.pop("charge_acceptance_fraction", None)
    electrical.pop("charge_conversion_per_nominal_charge", None)
    electrical.pop("charge_degradation_per_nominal_charge", None)
    electrical.pop("product_conductivity_ratio", None)
    electrical.update(
        terminal_axis="z",
        current_input="measured",
        current_profile_a=current_knots,
    )

    scenario = {
        "name": f"{preset_model['id']} 3D CUDA 1-RC replay",
        "simulation": {
            "duration_s": float(duration_s),
            "max_dt_s": min(float(output_interval_s), 5.0),
            "minimum_dt_s": 0.005,
            "output_interval_s": float(output_interval_s),
            "stability_factor": 0.4,
        },
        "cells": [
            {
                "id": "CELL",
                "material_id": preset_model["contents"]["material_id"],
                "geometry": deepcopy(geom),
                "thermal": thermal,
                "electrical": electrical,
                "runaway": {"energy_j": 0.0, "duration_s": 1.0},
            }
        ],
        "shells": [shell],
        "boundaries": boundaries,
        "ports": [],
        "interfaces": [],
        "primary_failures": [],
        "heating_protocols": [],
    }

    with tempfile.TemporaryDirectory(prefix="cat7_cuda_") as tmp:
        in_p = Path(tmp) / "scene.json"
        out_p = Path(tmp) / "trace.json"
        in_p.write_text(json.dumps(scenario))
        t0 = time.monotonic()
        proc = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, text=True)
        wall_s = time.monotonic() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"{preset_model['id']} thermal_replay failed: {proc.stderr}")
        trace = json.loads(out_p.read_text())

    names = [o["id"] for o in trace["objects"]]
    objs = np.array([v["object"] for v in trace["volumes"]], dtype=int)
    caps = np.array([v["capacity_j_per_k"] for v in trace["volumes"]], dtype=float)
    core_mask = objs == names.index("CELL")
    shell_mask = ~core_mask
    w_shell = np.where(shell_mask, caps, 0.0)
    w_shell /= w_shell.sum()
    t_out = np.array([s["time_s"] for s in trace["samples"]], dtype=float)
    temps = np.array([s["temperature_k"] for s in trace["samples"]], dtype=float)
    shell_k = temps @ w_shell
    return {
        "time_s": t_out,
        "shell_k": shell_k,
        "joule_j": float(trace["samples"][-1]["joule_j"]),
        "max_energy_residual_j": float(max(abs(s["thermal_residual_j"]) for s in trace["samples"])),
        "steps": int(trace["steps"]),
        "wall_s": round(wall_s, 3),
    }


def reduce_2rc_to_1rc(times: np.ndarray, current: np.ndarray, r0: float, branches: list[dict]) -> dict:
    """Fit optimal DC-preserving 1-RC (R_tot = r0 + sum r_i, alpha, tau_1) to an identified
    2-RC law on the training current profile, matching both terminal overpotential V_pol(t)
    and dissipative Joule power."""
    r_branches = [float(b["resistance_ohm"]) for b in branches]
    t_branches = [float(b["tau_s"]) for b in branches]
    r_tot = float(r0 + sum(r_branches))

    dt = np.diff(times)
    i0, i1 = current[:-1], current[1:]
    di = i1 - i0
    seg_i2 = dt * (i0 * i0 + i0 * di + (di * di) / 3.0)

    dv_2rc = r0 * current.copy()
    e_2rc_seg = r0 * seg_i2.copy()
    for rb, tb in zip(r_branches, t_branches):
        eff_b, zb = rc_linear_trajectory(times, current, 1.0, tb)
        dv_2rc += rb * zb
        e_2rc_seg += rb * eff_b
    total_e_2rc = float(np.sum(e_2rc_seg))

    # Dominant slow branch seed
    alpha_seed = sum(r_branches) / r_tot
    tau_seed = sum(rb * tb for rb, tb in zip(r_branches, t_branches)) / sum(r_branches)

    v_scale = max(1e-3, float(np.sqrt(np.mean(dv_2rc * dv_2rc))))
    p_2rc = np.divide(e_2rc_seg, dt, out=np.zeros_like(dt), where=dt > 0.0)
    p_scale = max(1e-3, float(np.sqrt(np.mean(p_2rc * p_2rc))))

    def res(x: np.ndarray) -> np.ndarray:
        alp = float(x[0])
        tau = math.exp(float(x[1]))
        eff_1rc, z1 = rc_linear_trajectory(times, current, alp, tau)
        dv_1rc = r_tot * ((1.0 - alp) * current + alp * z1)
        p_1rc = np.divide(r_tot * eff_1rc, dt, out=np.zeros_like(dt), where=dt > 0.0)
        rv = (dv_1rc - dv_2rc) / (v_scale * math.sqrt(len(dv_2rc)))
        rp = (p_1rc - p_2rc) / (p_scale * math.sqrt(len(p_2rc)))
        re_tot = np.array([2.0 * (float(np.sum(r_tot * eff_1rc)) - total_e_2rc) / max(1.0, total_e_2rc)])
        return np.concatenate([rv, rp, re_tot])

    opt = least_squares(
        res,
        np.array([alpha_seed, math.log(tau_seed)]),
        bounds=([0.05, math.log(min(t_branches))], [0.98, math.log(max(t_branches) * 1.5)]),
        x_scale="jac",
        max_nfev=80,
    )
    alp = float(opt.x[0])
    tau = float(math.exp(opt.x[1]))
    eff_1rc, z1 = rc_linear_trajectory(times, current, alp, tau)
    dv_1rc = r_tot * ((1.0 - alp) * current + alp * z1)
    e_1rc = float(np.sum(r_tot * eff_1rc))
    e_r0_only = float(np.sum(r0 * seg_i2))
    return {
        "r_tot_ohm": r_tot,
        "r0_eff_ohm": (1.0 - alp) * r_tot,
        "r1_eff_ohm": alp * r_tot,
        "polarization_resistance_fraction": alp,
        "polarization_tau_s": tau,
        "overpotential_rmse_vs_2rc_mv": float(np.sqrt(np.mean(np.square(dv_1rc - dv_2rc))) * 1e3),
        "joule_2rc_j": total_e_2rc,
        "joule_1rc_j": e_1rc,
        "joule_r0_only_j": e_r0_only,
        "joule_1rc_rel_error_pct": 100.0 * (e_1rc - total_e_2rc) / max(1e-9, total_e_2rc),
        "joule_r0_only_rel_error_pct": 100.0 * (e_r0_only - total_e_2rc) / max(1e-9, total_e_2rc),
    }


def thin_trace(t: np.ndarray, curr: np.ndarray, temp_k: np.ndarray, bath_k: np.ndarray | None = None, max_s: float = 6000.0):
    t = t - t[0]
    mask = t <= max_s + 1e-6
    t, curr, temp_k = t[mask], curr[mask], temp_k[mask]
    if bath_k is not None:
        bath_k = bath_k[mask]
    keep = np.r_[True, np.diff(t) > 1e-6]
    t, curr, temp_k = t[keep], curr[keep], temp_k[keep]
    if bath_k is not None:
        bath_k = bath_k[keep]
    dc = np.abs(np.diff(curr, prepend=curr[0]))
    dc2 = np.abs(np.diff(curr, append=curr[-1]))
    thin = np.r_[True, np.floor(t[1:]) != np.floor(t[:-1])] | (dc > 0.02) | (dc2 > 0.02)
    thin[0] = True
    thin[-1] = True
    t, curr, temp_k = t[thin], curr[thin], temp_k[thin]
    if bath_k is not None:
        bath_k = bath_k[thin]
    return t, curr, temp_k, bath_k


def build_monotone_temp_table(points_c_rtot: list[tuple[float, float]], ref_temp_k: float) -> list[list[float]]:
    pts = sorted(points_c_rtot, key=lambda kv: kv[0])
    tk = np.array([c + 273.15 for c, _ in pts], dtype=float)
    lr = np.log(np.array([r for _, r in pts], dtype=float))
    # Enforce non-increasing resistance with increasing temperature
    for i in range(1, len(lr)):
        if lr[i] > lr[i - 1]:
            lr[i] = lr[i - 1]
    ref_k = round(float(ref_temp_k), 4)
    l_ref = float(np.interp(ref_k, tk, lr))
    knots: list[list[float]] = []
    has_ref = False
    for t, l in zip(tk, lr):
        tk_r = round(float(t), 4)
        if abs(tk_r - ref_k) < 1e-3:
            knots.append([ref_k, 0.0])
            has_ref = True
        else:
            knots.append([tk_r, round(float(l - l_ref), 6)])
    if not has_ref:
        knots.append([ref_k, 0.0])
        knots.sort(key=lambda kv: kv[0])
    # Re-verify monotone non-increasing after rounding & reference insertion
    for i in range(1, len(knots)):
        if knots[i][1] > knots[i - 1][1]:
            knots[i][1] = knots[i - 1][1]
    return knots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument("--output", type=Path, default=ROOT / "data/calibration/catalog-7cells-cuda-1rc-20261122-r1")
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # =========================================================================
    # 1. Panasonic NCR18650PF (exact 1-RC + multi-T -20..+25 C, 5 measured-chamber drives)
    # =========================================================================
    pf_preset = load_json("examples/contracts/batteries/panasonic-ncr18650pf.json")
    pf_elec_all = load_json("examples/battery-models/panasonic-ncr18650pf-electrical-v2.json")["parameters"]
    pf_shell = load_json("examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json")["parameters"]
    pf_policy = Policy(ROOT / pf_elec_all["split_policy"]["path"], ROOT / pf_elec_all["source"], "panasonic-ncr18650pf")
    pf_25 = pf_elec_all["temperature_groups"]["25degC"]
    pf_r0 = median_mid_soc_r0(pf_25["soc"], pf_25["r0_ohm"])
    pf_r1 = float(pf_25["r1_ohm"])
    pf_rtot = pf_r0 + pf_r1
    pf_alpha = pf_r1 / pf_rtot
    pf_tau = float(pf_25["tau_s"])
    pf_pts = []
    for tc, gkey in [(-20.0, "-20degC"), (-10.0, "-10degC"), (0.0, "0degC"), (10.0, "10degC"), (25.0, "25degC")]:
        grp = pf_elec_all["temperature_groups"][gkey]
        pf_pts.append((tc, median_mid_soc_r0(grp["soc"], grp["r0_ohm"]) + float(grp["r1_ohm"])))
    # Smooth warm continuation to 45 C (-0.022 / K)
    pf_pts.append((45.0, pf_rtot * math.exp(-0.022 * 20.0)))
    pf_temp_table = build_monotone_temp_table(pf_pts, 298.15)

    pf_elec_v1 = deepcopy(pf_preset["contents"]["electrical"])
    pf_elec_v2 = {
        "resistance_ohm": round(pf_rtot, 8),
        "polarization_resistance_fraction": round(pf_alpha, 7),
        "polarization_tau_s": pf_tau,
        "reference_temperature_k": 298.15,
        "temperature_log_response": pf_temp_table,
        "min_resistance_ohm": 0.008,
        "max_resistance_ohm": 0.8,
    }
    pf_ch_rep = load_json("data/calibration/model-pf-measured-chamber-20261121-r2/report.json")
    pf_drives = [r for r in pf_ch_rep if r["current_peak_a"] > 1.0]
    pf_cases = []
    pf_h25 = math.exp(float(pf_shell["fixture_log_h"]["25degC"]))
    for r in pf_drives:
        p = ROOT / r["source"]
        pf_policy.allow_calibration_read(p)
        raw = loadmat(p, simplify_cells=True)["meas"]
        t_raw = np.asarray(raw["Time"], float).reshape(-1)
        ch_raw = np.asarray(raw["Chamber_Temp_degC"], float).reshape(-1)
        a = load_mat_trace(p)
        bath_k = np.interp(a["time"], t_raw, ch_raw) + 273.15
        t, curr, meas_k, bath_k = thin_trace(a["time"], a["current"], a["temperature_c"] + 273.15, bath_k)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        bk = compress_linear_profile(t, bath_k, tol=1e-3)
        res_v1 = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk)
        res_v2 = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        pf_cases.append({
            "id": r["id"], "split": r["split"],
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["panasonic-ncr18650pf"] = {"electrical_v2": pf_elec_v2, "r0_25c_ohm": pf_r0, "r1_25c_ohm": pf_r1, "cases": pf_cases}
    print("PF done:", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3)) for c in pf_cases], flush=True)

    # =========================================================================
    # 2. Samsung INR21700-30T (exact 1-RC + multi-T -10..+40 C, 6 McMaster drives/1C)
    # =========================================================================
    s30_preset = load_json("examples/contracts/batteries/samsung-inr21700-30t.json")
    s30_shell = load_json("examples/battery-models/samsung-inr21700-30t-chamber-shell-response-v1.json")["parameters"]
    s30_elec_all = load_json("examples/battery-models/samsung-inr21700-30t-electrical-v2.json")["parameters"]
    s30_policy = Policy(ROOT / s30_elec_all["split_policy"]["path"], ROOT / s30_elec_all["source"], "samsung-inr21700-30t")
    s30_el = s30_shell["electrical"]
    s30_r0 = median_mid_soc_r0(s30_el["soc"], s30_el["r0_reference_ohm"])
    s30_r1 = float(s30_el["r1_reference_ohm"])
    s30_rtot = s30_r0 + s30_r1
    s30_alpha = s30_r1 / s30_rtot
    s30_tau = s30_r1 * float(s30_el["capacitance_f"])
    s30_ref_k = round(float(s30_el["reference_temperature_k"]), 4)
    s30_pts = []
    for tc, gkey in [(-10.0, "-10degC"), (0.0, "0degC"), (10.0, "10degC"), (25.0, "25degC"), (40.0, "40degC")]:
        grp = s30_elec_all["temperature_groups"][gkey]
        s30_pts.append((tc, median_mid_soc_r0(grp["soc"], grp["r0_ohm"]) + float(grp["r1_ohm"])))
    s30_temp_table = build_monotone_temp_table(s30_pts, s30_ref_k)

    s30_elec_v1 = deepcopy(s30_preset["contents"]["electrical"])
    s30_elec_v2 = {
        "resistance_ohm": round(s30_rtot, 8),
        "polarization_resistance_fraction": round(s30_alpha, 7),
        "polarization_tau_s": round(s30_tau, 4),
        "reference_temperature_k": s30_ref_k,
        "temperature_log_response": s30_temp_table,
        "min_resistance_ohm": 0.003,
        "max_resistance_ohm": 0.4,
    }
    s30_h = math.exp(float(s30_shell["thermal_parameters"][2]))
    s30_targets = [
        ("25degC", "734_Cap_1C_25degC", "fit"),
        ("25degC", "734_US06_25degC", "fit"),
        ("40degC", "722_Cap_1C_40degC", "fit"),
        ("25degC", "734_UDDS_25degC", "development_check"),
        ("25degC", "734_HWFET_25degC", "development_check"),
        ("25degC", "734_Mixed1_25degC", "development_check"),
    ]
    s30_cases = []
    for folder, pat, role in s30_targets:
        p = next((ROOT / s30_elec_all["source"] / "raw" / folder).glob(f"*{pat}*.mat"))
        s30_policy.allow_calibration_read(p)
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, s30_preset, electrical_override=s30_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=s30_h, current_knots=ck)
        res_v2 = run_single_cell_cuda(args.binary, s30_preset, electrical_override=s30_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=s30_h, current_knots=ck)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        s30_cases.append({
            "id": p.name, "split": role,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["samsung-inr21700-30t"] = {"electrical_v2": s30_elec_v2, "r0_ref_ohm": s30_r0, "r1_ref_ohm": s30_r1, "cases": s30_cases}
    print("30T done:", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3)) for c in s30_cases], flush=True)

    # =========================================================================
    # 3. Kokam SLPB533459H4 (exact 1-RC at 40 C, Cell1/Cell2/Cell4/Cell8 + ExampleDC_C1)
    # =========================================================================
    kok_preset = load_json("examples/contracts/batteries/kokam-slpb533459h4.json")
    kok_elec = load_json("examples/battery-models/kokam-slpb533459h4-electrical-v1.json")
    kok_shell = load_json("examples/battery-models/kokam-slpb533459h4-shell-response-v1.json")["parameters"]
    kok_r0 = median_mid_soc_r0(kok_elec["soc"], kok_elec["r0_ohm"])
    kok_r1 = float(kok_elec["rc_branches"][0]["resistance_ohm"])
    kok_tau = float(kok_elec["rc_branches"][0]["tau_s"])
    kok_rtot = kok_r0 + kok_r1
    kok_alpha = kok_r1 / kok_rtot
    kok_elec_v1 = deepcopy(kok_preset["contents"]["electrical"])
    kok_elec_v2 = {
        "resistance_ohm": round(kok_rtot, 8),
        "polarization_resistance_fraction": round(kok_alpha, 7),
        "polarization_tau_s": kok_tau,
        "reference_temperature_k": 313.15,
        "temperature_log_slope_per_k": -0.02,
        "min_resistance_ohm": 0.008,
        "max_resistance_ohm": 0.5,
    }
    kok_h = float(kok_shell["fixture_h_w_m2_k"])
    kok_fit_ids, kok_dev_ids = calibration_cells(load_json("data/model-registry/splits/kokam-oxford-v1-v1.json"))
    kok_rows = (
        [(load_oxford_cell(cid, kok_elec), "fit") for cid in kok_fit_ids[:2]]
        + [(load_oxford_cell(cid, kok_elec), "development_check") for cid in kok_dev_ids]
        + [(load_oxford_example(kok_elec), "development_check")]
    )
    kok_cases = []
    for r, role in kok_rows:
        tr = r["trace"]
        t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=9000.0)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, kok_preset, electrical_override=kok_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=kok_h, current_knots=ck, pouch_broad_face_only=True)
        res_v2 = run_single_cell_cuda(args.binary, kok_preset, electrical_override=kok_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=kok_h, current_knots=ck, pouch_broad_face_only=True)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        kok_cases.append({
            "id": r["id"], "split": role,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["kokam-slpb533459h4"] = {"electrical_v2": kok_elec_v2, "r0_40c_ohm": kok_r0, "r1_40c_ohm": kok_r1, "cases": kok_cases}
    print("Kokam done:", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3)) for c in kok_cases], flush=True)

    # =========================================================================
    # 4. Turnigy Graphene 5000mAh 65C (exact 1-RC + 25/40 C warm slope)
    # =========================================================================
    tur_preset = load_json("examples/contracts/batteries/turnigy-graphene-5000mah-65c.json")
    tur_val_raw = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-warm-electrical-validated-v1.json")
    tur_val = tur_val_raw.get("parameters", tur_val_raw)
    tur_elec_v2_raw = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-electrical-v2.json")
    tur_elec_v2_src = tur_elec_v2_raw.get("parameters", tur_elec_v2_raw)
    tur_shell = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json")["parameters"]
    tur_policy = Policy(ROOT / tur_elec_v2_src["split_policy"]["path"], ROOT / tur_elec_v2_src["source"], "turnigy-graphene-5000mah-65c")
    tur_25 = tur_val["25 degC"]
    tur_40 = tur_val["40 degC"]
    tur_r0 = median_mid_soc_r0(tur_25["soc"], tur_25["r0_ohm"])
    tur_r1 = float(tur_25["r1_ohm"])
    tur_rtot = tur_r0 + tur_r1
    tur_alpha = tur_r1 / tur_rtot
    tur_tau = tur_r1 * float(tur_shell["electrical"]["capacitance_f"])  # 4.3108 s from warm shell fit
    tur_rtot_40 = median_mid_soc_r0(tur_40["soc"], tur_40["r0_ohm"]) + float(tur_40["r1_ohm"])
    tur_slope = math.log(tur_rtot_40 / tur_rtot) / 15.0

    tur_elec_v1 = deepcopy(tur_preset["contents"]["electrical"])
    tur_elec_v2 = {
        "resistance_ohm": round(tur_rtot, 8),
        "polarization_resistance_fraction": round(tur_alpha, 7),
        "polarization_tau_s": round(tur_tau, 4),
        "reference_temperature_k": 298.15,
        "temperature_log_slope_per_k": round(tur_slope, 6),
        "min_resistance_ohm": 0.0005,
        "max_resistance_ohm": 0.1,
    }
    tur_g_bath = math.exp(float(tur_shell["parameters"][2]))
    tur_targets = [
        ("25 degC", "Dis_0p5C_25degC", "fit"),
        ("25 degC", "Dis_2C_25degC", "development_check"),
        ("25 degC", "US06_25degC", "development_check"),
        ("25 degC", "Mixed2_25degC", "development_check"),
        ("25 degC", "Mixed3_25degC", "development_check"),
    ]
    tur_cases = []
    for folder, pat, role in tur_targets:
        p = next((ROOT / tur_elec_v2_src["source"] / "raw" / folder).glob(f"*{pat}*.mat"))
        a = read_turnigy(p, tur_policy)
        t, curr, meas_k, _ = thin_trace(a["time"], a["current"], a["temperature_c"] + 273.15)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, tur_preset, electrical_override=tur_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=10.0, current_knots=ck, pouch_broad_face_only=True, explicit_total_boundary_g=tur_g_bath)
        res_v2 = run_single_cell_cuda(args.binary, tur_preset, electrical_override=tur_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=10.0, current_knots=ck, pouch_broad_face_only=True, explicit_total_boundary_g=tur_g_bath)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        tur_cases.append({
            "id": p.name, "split": role,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["turnigy-graphene-5000mah-65c"] = {"electrical_v2": tur_elec_v2, "r0_25c_ohm": tur_r0, "r1_25c_ohm": tur_r1, "cases": tur_cases}
    print("Turnigy done:", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3)) for c in tur_cases], flush=True)

    # =========================================================================
    # 5. Panasonic NCR18650B (2-RC -> optimal DC-preserving 1-RC on 2_009 fit, verified on 2_010)
    # =========================================================================
    ncr_preset = load_json("examples/contracts/batteries/panasonic-ncr18650b.json")
    ncr_elec = load_json("examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json")["parameters"]
    ncr_shell = load_json("examples/battery-models/panasonic-ncr18650b-shell-response-v1.json")["parameters"]
    ncr_r0 = median_mid_soc_r0(ncr_elec["soc"], ncr_elec["r0_ohm"])
    ncr_src = NcrSource(ROOT / "data/experiments/panasonic-ncr18650b-vvirtual-v1", ROOT / "data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json")
    ncr_fit_row = load_ncr_rtp_row(ncr_src, "2_009")
    ncr_dev_row = load_ncr_rtp_row(ncr_src, "2_010")
    t_fit_f, i_fit_f, _, _ = thin_trace(ncr_fit_row["trace"]["time"], ncr_fit_row["trace"]["current"], ncr_fit_row["trace"]["temperature_c"] + 273.15, max_s=60000.0)
    ncr_red = reduce_2rc_to_1rc(t_fit_f, i_fit_f, ncr_r0, ncr_elec["rc_branches"])

    ncr_elec_v1 = deepcopy(ncr_preset["contents"]["electrical"])
    ncr_elec_v2 = {
        "resistance_ohm": round(ncr_red["r_tot_ohm"], 8),
        "polarization_resistance_fraction": round(ncr_red["polarization_resistance_fraction"], 7),
        "polarization_tau_s": round(ncr_red["polarization_tau_s"], 4),
        "reference_temperature_k": 298.15,
        "temperature_log_slope_per_k": -0.025,
        "min_resistance_ohm": 0.01,
        "max_resistance_ohm": 0.8,
    }
    ncr_h = math.exp(float(ncr_shell["parameters"][2]))
    ncr_cases = []
    for r, role in [(ncr_fit_row, "fit"), (ncr_dev_row, "development_check")]:
        tr = r["trace"]
        # First 6000 s covers initial rest + complete 1C reference discharge + thermal recovery
        t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=6000.0)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck)
        res_v2 = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        ncr_cases.append({
            "id": r["id"], "split": role,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["panasonic-ncr18650b"] = {"electrical_v2": ncr_elec_v2, "reduction_2rc_to_1rc": ncr_red, "cases": ncr_cases}
    print("NCR18650B done:", ncr_red["overpotential_rmse_vs_2rc_mv"], "mV;", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3)) for c in ncr_cases], flush=True)

    # =========================================================================
    # 6. A123 ANR26650M1-B (2-RC -> optimal DC-preserving 1-RC on 95k HPPC+1Ca fit, verified on 1Cb)
    # =========================================================================
    a123_preset = load_json("examples/contracts/batteries/a123-anr26650m1-b.json")
    a123_elec = load_json("examples/battery-models/a123-anr26650m1-b-electrical-v1.json")["parameters"]
    a123_shell = load_json("examples/battery-models/a123-anr26650m1-b-shell-response-v1.json")["parameters"]
    a123_r0 = median_mid_soc_r0(a123_elec["soc"], a123_elec["r0_ohm"])
    a123_pol = load_json("data/model-registry/splits/a123-26650-aging-v1-v2.json")
    assert "95k km case" in a123_pol["fit"]
    with tempfile.TemporaryDirectory(prefix="a123_mat_") as tmp_z:
        a123_rows_list = extract_a123("95k km case", "951", Path(tmp_z))
    a123_traces = {r["family"]: r["trace"] for r in a123_rows_list}
    t_hp, i_hp, _, _ = thin_trace(a123_traces["HPPC"]["time"], a123_traces["HPPC"]["current"], a123_traces["HPPC"]["temperature_c"] + 273.15, max_s=60000.0)
    a123_red = reduce_2rc_to_1rc(t_hp, i_hp, a123_r0, a123_elec["rc_branches"])

    a123_elec_v1 = deepcopy(a123_preset["contents"]["electrical"])
    a123_elec_v2 = {
        "resistance_ohm": round(a123_red["r_tot_ohm"], 8),
        "polarization_resistance_fraction": round(a123_red["polarization_resistance_fraction"], 7),
        "polarization_tau_s": round(a123_red["polarization_tau_s"], 4),
        "reference_temperature_k": 298.15,
        "temperature_log_slope_per_k": -0.018,
        "min_resistance_ohm": 0.002,
        "max_resistance_ohm": 0.3,
    }
    a123_h = float(a123_shell["fixture_h_w_m2_k"])
    a123_cases = []
    for suf, role in [("Cap_1Ca", "fit"), ("Cap_1Cb", "development_check"), ("HPPC", "fit")]:
        tr = a123_traces[suf]
        t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=5400.0)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, a123_preset, electrical_override=a123_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=a123_h, current_knots=ck)
        res_v2 = run_single_cell_cuda(args.binary, a123_preset, electrical_override=a123_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=a123_h, current_knots=ck)
        m1 = np.interp(res_v1["time_s"], t, meas_k)
        a123_cases.append({
            "id": f"95k/{suf}", "split": role,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v1_joule_j": res_v1["joule_j"], "v2_joule_j": res_v2["joule_j"],
            "v2_max_energy_residual_j": res_v2["max_energy_residual_j"],
        })
    results["a123-anr26650m1-b"] = {"electrical_v2": a123_elec_v2, "reduction_2rc_to_1rc": a123_red, "cases": a123_cases}
    print("A123 done:", a123_red["overpotential_rmse_vs_2rc_mv"], "mV;", [(c["id"], round(c["v1_r0_only_rmse_k"], 3), round(c["v2_1rc_rmse_k"], 3), round(c["v1_joule_j"], 1), round(c["v2_joule_j"], 1)) for c in a123_cases], flush=True)

    # =========================================================================
    # 7. LG E66 (65 Ah EV Pouch: 2-RC -> optimal DC-preserving 1-RC on 31974_HPPC + multi-T -20..+40 C)
    # =========================================================================
    e66_preset = load_json("examples/contracts/batteries/lg-e66.json")
    e66_all = load_json("examples/battery-models/lg-e66-electrical-v4.json")["parameters"]
    e66_25 = e66_all["temperature_groups"]["25degC"]
    e66_r0 = median_mid_soc_r0(e66_25["soc"], e66_25["r0_ohm"])
    e66_pol_path = ROOT / e66_all["split_policy"]["path"]
    e66_src_root = ROOT / e66_all["source"]
    e66_policy = Policy(e66_pol_path, e66_src_root, "lg-e66")
    e66_hppc_path = ROOT / e66_25["sources"][2]["path"]
    e66_tr = read_e66(e66_hppc_path, e66_policy)
    t_e66, i_e66, meas_e66_k, _ = thin_trace(e66_tr["time"], e66_tr["current"], e66_tr["temperature_c"] + 273.15, max_s=60000.0)
    e66_red = reduce_2rc_to_1rc(t_e66, i_e66, e66_r0, e66_25["rc_branches"])

    e66_pts = []
    for tc, gkey in [(-20.0, "-20degC"), (-10.0, "-10degC"), (0.0, "0degC"), (10.0, "10degC"), (25.0, "25degC"), (40.0, "40degC")]:
        grp = e66_all["temperature_groups"][gkey]
        r_sum = median_mid_soc_r0(grp["soc"], grp["r0_ohm"]) + sum(float(b["resistance_ohm"]) for b in grp["rc_branches"])
        e66_pts.append((tc, r_sum))
    e66_temp_table = build_monotone_temp_table(e66_pts, 298.15)

    e66_elec_v1 = deepcopy(e66_preset["contents"]["electrical"])
    e66_elec_v2 = {
        "resistance_ohm": round(e66_red["r_tot_ohm"], 8),
        "polarization_resistance_fraction": round(e66_red["polarization_resistance_fraction"], 7),
        "polarization_tau_s": round(e66_red["polarization_tau_s"], 4),
        "reference_temperature_k": 298.15,
        "temperature_log_response": e66_temp_table,
        "min_resistance_ohm": 0.00015,
        "max_resistance_ohm": 0.08,
    }
    # Verify on 3D CUDA across the active 5400 s 65 Ah HPPC window (note: single-cell h is unmeasured in vehicle module)
    t_e66_w, i_e66_w, meas_e66_w, _ = thin_trace(e66_tr["time"], e66_tr["current"], e66_tr["temperature_c"] + 273.15, max_s=5400.0)
    ck_e66 = compress_linear_profile(t_e66_w, i_e66_w, tol=1e-3)
    res_e66_v1 = run_single_cell_cuda(args.binary, e66_preset, electrical_override=e66_elec_v1, duration_s=float(t_e66_w[-1]), output_interval_s=5.0, initial_k=float(meas_e66_w[0]), bath_k=float(meas_e66_w[0]), bath_h=15.0, current_knots=ck_e66, pouch_broad_face_only=True)
    res_e66_v2 = run_single_cell_cuda(args.binary, e66_preset, electrical_override=e66_elec_v2, duration_s=float(t_e66_w[-1]), output_interval_s=5.0, initial_k=float(meas_e66_w[0]), bath_k=float(meas_e66_w[0]), bath_h=15.0, current_knots=ck_e66, pouch_broad_face_only=True)
    # Exact 2-RC Joule heat on the same 5400 s window (at 25 C)
    dt_w = np.diff(t_e66_w)
    i0w, i1w = i_e66_w[:-1], i_e66_w[1:]
    diw = i1w - i0w
    e_2rc_w = e66_r0 * float(np.sum(dt_w * (i0w * i0w + i0w * diw + diw * diw / 3.0)))
    for b in e66_25["rc_branches"]:
        eb, _ = rc_linear_trajectory(t_e66_w, i_e66_w, 1.0, float(b["tau_s"]))
        e_2rc_w += float(b["resistance_ohm"]) * float(np.sum(eb))
    results["lg-e66"] = {
        "electrical_v2": e66_elec_v2,
        "reduction_2rc_to_1rc": e66_red,
        "cuda_5400s_hppc_check": {
            "id": e66_hppc_path.name,
            "split": "fit",
            "reference_2rc_joule_25c_j": e_2rc_w,
            "v1_r0_only_cuda_joule_j": res_e66_v1["joule_j"],
            "v2_1rc_cuda_joule_j": res_e66_v2["joule_j"],
            "v2_max_energy_residual_j": res_e66_v2["max_energy_residual_j"],
            "note": "Cell tested inside liquid-cooled Porsche Taycan module; single-cell convection h unmeasured, so CUDA check verifies exact 1-RC vs 2-RC Joule calorimetry and energy conservation.",
        },
    }
    print("E66 done:", e66_red["overpotential_rmse_vs_2rc_mv"], "mV; 5400s Joule 2RC=", round(e_2rc_w, 1), "J vs v1(R0)=", round(res_e66_v1["joule_j"], 1), "J vs v2(1RC)=", round(res_e66_v2["joule_j"], 1), "J", flush=True)

    summary = {
        "campaign": "catalog-7cells-cuda-1rc-20261122-r1",
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "final_validation_opened": False,
        "models": results,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved 7-cell 3D CUDA 1-RC report to {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
