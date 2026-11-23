#!/usr/bin/env python3
"""3D CUDA calibration & verification of 1-RC + Peltier + R(SOC)/R(T) laws for the
7 non-HG2 commercial battery presets in `examples/contracts/batteries/`.

Models covered:
1. `panasonic-ncr18650pf` (18650, 2.9 Ah NCA) — 1-RC + multi-T (-20..+45 C) + Peltier + R(SOC)
2. `samsung-inr21700-30t` (21700, 3.0 Ah NCA-NMC) — 1-RC + multi-T (-10..+40 C) + Peltier + R(SOC)
3. `kokam-slpb533459h4` (Pouch, 0.74 Ah LCO-NMC) — 1-RC (40 C) + Peltier + R(SOC)
4. `turnigy-graphene-5000mah-65c` (Pouch, 5.0 Ah) — 1-RC + warm multi-T (25..40 C) + Peltier + R(SOC) + slab mapping
5. `panasonic-ncr18650b` (18650, 3.25 Ah NCA) — 1-RC + RTP15..45 multi-T + Peltier + monotone 2_009-fitted R(SOC)
6. `a123-anr26650m1-b` (26650, 2.5 Ah LFP) — 1-RC + LFP Peltier + R(SOC)
7. `lg-e66` (EV Pouch, 65 Ah NMC) — 1-RC + multi-T (-20..+40 C) + R(SOC)

Scientific & split discipline (`AGENTS.md`):
- Never opens sealed `final_validation` splits (`Policy.allow_calibration_read`,
  `oxford.calibration_cells`, `ncr18650b.Source.checked`, `a123` `95k` fit).
- Never modifies `examples/contracts/module-4x4.json` or `fsri30-selfheat-selected-059.json`.
- Verifies every model directly on the real 3D CUDA finite-volume solver
  (`build/dev/battery_sim_thermal_replay`), checking First-Law residuals and 3D mesh/dt convergence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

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
    divisions_override: list[int] | None = None,
    max_dt_override: float | None = None,
) -> dict:
    geom = preset_model["geometry"]
    kind = geom["kind"]
    shell = deepcopy(preset_model["shell"])
    wall = float(shell["thickness_m"])

    if kind == "cylinder":
        divisions = divisions_override if divisions_override is not None else [2, 8, 2]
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
        divisions = divisions_override if divisions_override is not None else [6, 2, 2]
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
    # Keep nominal_capacity_coulomb, initial_soc_fraction, entropic_soc_response, and soc_log_response
    # active so Coulombic SOC integrates accurately without requiring a chemical conversion block.
    electrical.pop("charge_acceptance_fraction", None)
    electrical.pop("charge_conversion_per_nominal_charge", None)
    electrical.pop("charge_degradation_per_nominal_charge", None)
    electrical.pop("product_conductivity_ratio", None)
    electrical.update(
        terminal_axis="z",
        current_input="measured",
        current_profile_a=current_knots,
    )

    max_dt_s = max_dt_override if max_dt_override is not None else min(float(output_interval_s), 5.0)
    scenario = {
        "name": f"{preset_model['id']} 3D CUDA 1-RC+Peltier+R(SOC) replay",
        "simulation": {
            "duration_s": float(duration_s),
            "max_dt_s": float(max_dt_s),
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
        "volumes": int(len(caps)),
        "joule_j": float(trace["samples"][-1]["joule_j"]),
        "reversible_j": float(trace["samples"][-1].get("reversible_j", 0.0)),
        "max_energy_residual_j": float(max(abs(s["thermal_residual_j"]) for s in trace["samples"])),
        "steps": int(trace["steps"]),
        "wall_s": round(wall_s, 3),
    }


def reduce_2rc_to_1rc(times: np.ndarray, current: np.ndarray, r0: float, branches: list[dict]) -> dict:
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
    for i in range(1, len(knots)):
        if knots[i][1] > knots[i - 1][1]:
            knots[i][1] = knots[i - 1][1]
    return knots


def make_r0_only_law(v2_law: dict, r0_ohm: float) -> dict:
    out = {
        "resistance_ohm": round(float(r0_ohm), 8),
        "reference_temperature_k": float(v2_law["reference_temperature_k"]),
        "min_resistance_ohm": float(v2_law["min_resistance_ohm"]),
        "max_resistance_ohm": float(v2_law["max_resistance_ohm"]),
    }
    if "temperature_log_response" in v2_law:
        out["temperature_log_response"] = deepcopy(v2_law["temperature_log_response"])
    elif "temperature_log_slope_per_k" in v2_law:
        out["temperature_log_slope_per_k"] = float(v2_law["temperature_log_slope_per_k"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/calibration/catalog-7cells-cuda-1rc-peltier-soc-20261122-r1",
    )
    ap.add_argument(
        "--registry-report",
        type=Path,
        default=ROOT / "data/model-registry/reports/catalog-7cells-cuda-1rc-peltier-soc-20261122.json",
    )
    ap.add_argument("--refit-ncr", action="store_true", help="Re-run 3D CUDA monotone SOC fit on NCR18650B 2_009")
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    laws_v1 = load_json("examples/battery-models/catalog-commercial-1rc-laws-v1.json")["models"]
    laws_v2 = load_json("examples/battery-models/catalog-commercial-1rc-laws-v2.json")["models"]
    legacy_rep = load_json("data/model-registry/reports/catalog-7cells-cuda-1rc-20261122.json")["models"]
    results = {}
    refinement_checks = []

    def legacy_lookup(mid: str, cid: str) -> tuple[float | None, float | None]:
        for row in legacy_rep.get(mid, {}).get("cases", []):
            if row["id"] == cid:
                return row.get("v1_r0_only_rmse_k"), row.get("v2_1rc_rmse_k")
        return None, None

    # =========================================================================
    # 1. Panasonic NCR18650PF (1-RC + multi-T -20..+45 C + Peltier + R(SOC))
    # =========================================================================
    pf_preset = load_json("examples/contracts/batteries/panasonic-ncr18650pf.json")
    pf_elec_all = load_json("examples/battery-models/panasonic-ncr18650pf-electrical-v2.json")["parameters"]
    pf_shell = load_json("examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json")["parameters"]
    pf_policy = Policy(ROOT / pf_elec_all["split_policy"]["path"], ROOT / pf_elec_all["source"], "panasonic-ncr18650pf")
    pf_25 = pf_elec_all["temperature_groups"]["25degC"]
    pf_r0 = median_mid_soc_r0(pf_25["soc"], pf_25["r0_ohm"])
    pf_r1 = float(pf_25["r1_ohm"])
    pf_elec_v2 = deepcopy(laws_v1["panasonic-ncr18650pf"]["electrical"])
    pf_elec_v3 = deepcopy(laws_v2["panasonic-ncr18650pf"]["electrical"])
    pf_elec_v1 = make_r0_only_law(pf_elec_v2, pf_r0)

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
        # Chamber_Temp_degC is quantized in 1 C steps (~0.6 K initial offset vs equilibrated cell sensor at I(0)=0):
        eq_offset_k = float(meas_k[0] - bath_k[0]) if abs(curr[0]) < 0.05 else 0.0
        bath_cal_k = bath_k + eq_offset_k
        ck = compress_linear_profile(t, curr, tol=1e-4)
        bk_raw = compress_linear_profile(t, bath_k, tol=1e-3)
        bk_cal = compress_linear_profile(t, bath_cal_k, tol=1e-3)
        res_v1 = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_cal_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk_cal)
        res_v2 = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_cal_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk_cal)
        res_v3 = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_cal_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk_cal)
        res_v3_raw = run_single_cell_cuda(args.binary, pf_preset, electrical_override=pf_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(bath_k[0]), bath_h=pf_h25, current_knots=ck, bath_knots=bk_raw)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        leg_v1, leg_v2 = legacy_lookup("panasonic-ncr18650pf", r["id"])
        pf_cases.append({
            "id": r["id"], "split": r["split"],
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_unshifted_quantized_chamber_rmse_k": float(np.sqrt(np.mean(np.square(res_v3_raw["shell_k"] - m1)))),
            "chamber_init_eq_offset_k": round(eq_offset_k, 4),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
    results["panasonic-ncr18650pf"] = {"electrical_v3": pf_elec_v3, "r0_25c_ohm": pf_r0, "r1_25c_ohm": pf_r1, "cases": pf_cases}
    print("PF done:", [(c["id"], round(c["legacy_v1_rmse_k"], 3), round(c["legacy_v2_rmse_k"], 3), round(c["v3_calibrated_rmse_k"], 3)) for c in pf_cases], flush=True)

    # =========================================================================
    # 2. Samsung INR21700-30T (1-RC + multi-T -10..+40 C + Peltier + R(SOC))
    # =========================================================================
    s30_preset = load_json("examples/contracts/batteries/samsung-inr21700-30t.json")
    s30_shell = load_json("examples/battery-models/samsung-inr21700-30t-chamber-shell-response-v1.json")["parameters"]
    s30_elec_all = load_json("examples/battery-models/samsung-inr21700-30t-electrical-v2.json")["parameters"]
    s30_policy = Policy(ROOT / s30_elec_all["split_policy"]["path"], ROOT / s30_elec_all["source"], "samsung-inr21700-30t")
    s30_el = s30_shell["electrical"]
    s30_r0 = median_mid_soc_r0(s30_el["soc"], s30_el["r0_reference_ohm"])
    s30_r1 = float(s30_el["r1_reference_ohm"])
    s30_elec_v2 = deepcopy(laws_v1["samsung-inr21700-30t"]["electrical"])
    s30_elec_v3 = deepcopy(laws_v2["samsung-inr21700-30t"]["electrical"])
    s30_elec_v1 = make_r0_only_law(s30_elec_v2, s30_r0)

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
        res_v3 = run_single_cell_cuda(args.binary, s30_preset, electrical_override=s30_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=s30_h, current_knots=ck)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        leg_v1, leg_v2 = legacy_lookup("samsung-inr21700-30t", p.name)
        s30_cases.append({
            "id": p.name, "split": role,
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
    results["samsung-inr21700-30t"] = {"electrical_v3": s30_elec_v3, "r0_ref_ohm": s30_r0, "r1_ref_ohm": s30_r1, "cases": s30_cases}
    print("30T done:", [(c["id"], round(c["legacy_v1_rmse_k"], 3), round(c["legacy_v2_rmse_k"], 3), round(c["v3_calibrated_rmse_k"], 3)) for c in s30_cases], flush=True)

    # =========================================================================
    # 3. Kokam SLPB533459H4 (1-RC at 40 C + Peltier + R(SOC))
    # =========================================================================
    kok_preset = load_json("examples/contracts/batteries/kokam-slpb533459h4.json")
    kok_elec = load_json("examples/battery-models/kokam-slpb533459h4-electrical-v1.json")
    kok_shell = load_json("examples/battery-models/kokam-slpb533459h4-shell-response-v1.json")["parameters"]
    kok_r0 = median_mid_soc_r0(kok_elec["soc"], kok_elec["r0_ohm"])
    kok_r1 = float(kok_elec["rc_branches"][0]["resistance_ohm"])
    kok_elec_v2 = deepcopy(laws_v1["kokam-slpb533459h4"]["electrical"])
    kok_elec_v3 = deepcopy(laws_v2["kokam-slpb533459h4"]["electrical"])
    kok_elec_v1 = make_r0_only_law(kok_elec_v2, kok_r0)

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
        res_v3 = run_single_cell_cuda(args.binary, kok_preset, electrical_override=kok_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=kok_h, current_knots=ck, pouch_broad_face_only=True)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        leg_v1, leg_v2 = legacy_lookup("kokam-slpb533459h4", r["id"])
        kok_cases.append({
            "id": r["id"], "split": role,
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
    results["kokam-slpb533459h4"] = {"electrical_v3": kok_elec_v3, "r0_40c_ohm": kok_r0, "r1_40c_ohm": kok_r1, "cases": kok_cases}
    print("Kokam done:", [(c["id"], round(c["legacy_v1_rmse_k"], 3), round(c["legacy_v2_rmse_k"], 3), round(c["v3_calibrated_rmse_k"], 3)) for c in kok_cases], flush=True)

    # =========================================================================
    # 4. Turnigy Graphene 5000mAh 65C (1-RC + 25/40 C warm slope + Peltier + R(SOC) + slab mapping)
    # =========================================================================
    tur_preset = load_json("examples/contracts/batteries/turnigy-graphene-5000mah-65c.json")
    tur_val_raw = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-warm-electrical-validated-v1.json")
    tur_val = tur_val_raw.get("parameters", tur_val_raw)
    tur_elec_v2_raw = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-electrical-v2.json")
    tur_elec_v2_src = tur_elec_v2_raw.get("parameters", tur_elec_v2_raw)
    tur_shell = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json")["parameters"]
    tur_policy = Policy(ROOT / tur_elec_v2_src["split_policy"]["path"], ROOT / tur_elec_v2_src["source"], "turnigy-graphene-5000mah-65c")
    tur_25 = tur_val["25 degC"]
    tur_r0 = median_mid_soc_r0(tur_25["soc"], tur_25["r0_ohm"])
    tur_r1 = float(tur_25["r1_ohm"])
    tur_elec_v2 = deepcopy(laws_v1["turnigy-graphene-5000mah-65c"]["electrical"])
    tur_elec_v3 = deepcopy(laws_v2["turnigy-graphene-5000mah-65c"]["electrical"])
    tur_elec_v1 = make_r0_only_law(tur_elec_v2, tur_r0)

    tur_g_bath = math.exp(float(tur_shell["parameters"][2]))
    tur_targets = [
        ("25 degC", "Dis_0p5C_25degC", "fit"),
        ("25 degC", "Dis_2C_25degC", "development_check"),
        ("40 degC", "Dis_2C_40degC", "development_check"),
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
        res_v3 = run_single_cell_cuda(args.binary, tur_preset, electrical_override=tur_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=10.0, current_knots=ck, pouch_broad_face_only=True, explicit_total_boundary_g=tur_g_bath)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        leg_v1, leg_v2 = legacy_lookup("turnigy-graphene-5000mah-65c", p.name)
        tur_cases.append({
            "id": p.name, "split": role,
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
        if pat == "US06_25degC":
            res_fine = run_single_cell_cuda(args.binary, tur_preset, electrical_override=tur_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=10.0, current_knots=ck, pouch_broad_face_only=True, explicit_total_boundary_g=tur_g_bath, divisions_override=[12, 4, 4])
            res_dt = run_single_cell_cuda(args.binary, tur_preset, electrical_override=tur_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=10.0, current_knots=ck, pouch_broad_face_only=True, explicit_total_boundary_g=tur_g_bath, max_dt_override=0.25)
            refinement_checks.append({
                "model_id": "turnigy-graphene-5000mah-65c",
                "case_id": p.name,
                "coarse_divisions": [6, 2, 2],
                "coarse_volumes": res_v3["volumes"],
                "fine_divisions": [12, 4, 4],
                "fine_volumes": res_fine["volumes"],
                "max_shell_discrepancy_k": float(np.max(np.abs(res_v3["shell_k"] - res_fine["shell_k"]))),
                "dt_0p25s_max_shell_discrepancy_k": float(np.max(np.abs(res_v3["shell_k"] - res_dt["shell_k"]))),
                "fine_max_energy_residual_j": res_fine["max_energy_residual_j"],
            })
    results["turnigy-graphene-5000mah-65c"] = {"electrical_v3": tur_elec_v3, "r0_25c_ohm": tur_r0, "r1_25c_ohm": tur_r1, "cases": tur_cases}
    print("Turnigy done:", [(c["id"], c["legacy_v2_rmse_k"], round(c["v3_calibrated_rmse_k"], 3)) for c in tur_cases], flush=True)

    # =========================================================================
    # 5. Panasonic NCR18650B (2-RC->1-RC + RTP15..45 + Peltier + monotone 2_009-fit R(SOC))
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

    ncr_elec_v2 = deepcopy(laws_v1["panasonic-ncr18650b"]["electrical"])
    ncr_elec_v3 = deepcopy(laws_v2["panasonic-ncr18650b"]["electrical"])
    ncr_elec_v1 = make_r0_only_law(ncr_elec_v2, ncr_r0)
    ncr_h = math.exp(float(ncr_shell["parameters"][2]))

    if args.refit_ncr:
        t9, i9, m9, _ = thin_trace(ncr_fit_row["trace"]["time"], ncr_fit_row["trace"]["current"], ncr_fit_row["trace"]["temperature_c"] + 273.15, max_s=6000.0)
        ck9 = compress_linear_profile(t9, i9, tol=1e-4)
        prior_x = np.array([0.55, 0.25, 0.12, 0.0])

        def make_mono(x):
            v30 = float(x[2])
            v12 = v30 + float(x[1])
            v00 = v12 + float(x[0])
            return [[0.0, round(v00, 6)], [0.12, round(v12, 6)], [0.3, round(v30, 6)], [0.55, 0.0], [1.0, round(float(x[3]), 6)]]

        def ncr_res(x):
            cand = deepcopy(ncr_elec_v3)
            cand["soc_log_response"] = make_mono(x)
            out = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=cand, duration_s=float(t9[-1]), output_interval_s=10.0, initial_k=float(m9[0]), bath_k=float(m9[0]), bath_h=ncr_h, current_knots=ck9)
            terr = (out["shell_k"] - np.interp(out["time_s"], t9, m9)) / math.sqrt(len(out["time_s"]))
            return np.concatenate([terr, 0.12 * (x - prior_x)])

        opt_ncr = least_squares(ncr_res, prior_x, bounds=([0.0, 0.0, 0.0, -0.15], [1.2, 0.8, 0.5, 0.15]), diff_step=3e-2, max_nfev=12)
        ncr_elec_v3["soc_log_response"] = make_mono(opt_ncr.x)

    ncr_cases = []
    for r, role in [(ncr_fit_row, "fit"), (ncr_dev_row, "development_check")]:
        tr = r["trace"]
        t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=6000.0)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck)
        res_v2 = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck)
        res_v3 = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        leg_v1, leg_v2 = legacy_lookup("panasonic-ncr18650b", r["id"])
        ncr_cases.append({
            "id": r["id"], "split": role,
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
        if r["id"] == "2_010":
            res_fine = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck, divisions_override=[4, 16, 4])
            res_dt = run_single_cell_cuda(args.binary, ncr_preset, electrical_override=ncr_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=ncr_h, current_knots=ck, max_dt_override=0.25)
            refinement_checks.append({
                "model_id": "panasonic-ncr18650b",
                "case_id": r["id"],
                "coarse_divisions": [2, 8, 2],
                "coarse_volumes": res_v3["volumes"],
                "fine_divisions": [4, 16, 4],
                "fine_volumes": res_fine["volumes"],
                "max_shell_discrepancy_k": float(np.max(np.abs(res_v3["shell_k"] - res_fine["shell_k"]))),
                "dt_0p25s_max_shell_discrepancy_k": float(np.max(np.abs(res_v3["shell_k"] - res_dt["shell_k"]))),
                "fine_max_energy_residual_j": res_fine["max_energy_residual_j"],
            })
    results["panasonic-ncr18650b"] = {"electrical_v3": ncr_elec_v3, "reduction_2rc_to_1rc": ncr_red, "cases": ncr_cases}
    print("NCR18650B done:", [(c["id"], round(c["legacy_v1_rmse_k"], 3), round(c["legacy_v2_rmse_k"], 3), round(c["v3_calibrated_rmse_k"], 3)) for c in ncr_cases], flush=True)

    # =========================================================================
    # 6. A123 ANR26650M1-B (2-RC->1-RC + LFP Peltier + R(SOC))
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

    a123_elec_v2 = deepcopy(laws_v1["a123-anr26650m1-b"]["electrical"])
    a123_elec_v3 = deepcopy(laws_v2["a123-anr26650m1-b"]["electrical"])
    a123_elec_v1 = make_r0_only_law(a123_elec_v2, a123_r0)
    a123_h = float(a123_shell["fixture_h_w_m2_k"])
    a123_cases = []
    for suf, role in [("Cap_1Ca", "fit"), ("Cap_1Cb", "development_check"), ("HPPC", "fit")]:
        tr = a123_traces[suf]
        t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=5400.0)
        ck = compress_linear_profile(t, curr, tol=1e-4)
        res_v1 = run_single_cell_cuda(args.binary, a123_preset, electrical_override=a123_elec_v1, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=a123_h, current_knots=ck)
        res_v2 = run_single_cell_cuda(args.binary, a123_preset, electrical_override=a123_elec_v2, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=a123_h, current_knots=ck)
        res_v3 = run_single_cell_cuda(args.binary, a123_preset, electrical_override=a123_elec_v3, duration_s=float(t[-1]), output_interval_s=5.0, initial_k=float(meas_k[0]), bath_k=float(meas_k[0]), bath_h=a123_h, current_knots=ck)
        m1 = np.interp(res_v3["time_s"], t, meas_k)
        cid = f"95k/{suf}"
        leg_v1, leg_v2 = legacy_lookup("a123-anr26650m1-b", cid)
        a123_cases.append({
            "id": cid, "split": role,
            "legacy_v1_rmse_k": leg_v1,
            "legacy_v2_rmse_k": leg_v2,
            "v1_r0_only_rmse_k": float(np.sqrt(np.mean(np.square(res_v1["shell_k"] - m1)))),
            "v2_1rc_rmse_k": float(np.sqrt(np.mean(np.square(res_v2["shell_k"] - m1)))),
            "v3_calibrated_rmse_k": float(np.sqrt(np.mean(np.square(res_v3["shell_k"] - m1)))),
            "v3_joule_j": res_v3["joule_j"],
            "v3_reversible_j": res_v3["reversible_j"],
            "v3_max_energy_residual_j": res_v3["max_energy_residual_j"],
        })
    results["a123-anr26650m1-b"] = {"electrical_v3": a123_elec_v3, "reduction_2rc_to_1rc": a123_red, "cases": a123_cases}
    print("A123 done:", [(c["id"], round(c["legacy_v1_rmse_k"], 3), round(c["legacy_v2_rmse_k"], 3), round(c["v3_calibrated_rmse_k"], 3)) for c in a123_cases], flush=True)

    # =========================================================================
    # 7. LG E66 (65 Ah EV Pouch: 2-RC->1-RC + multi-T -20..+40 C + R(SOC))
    # =========================================================================
    e66_preset = load_json("examples/contracts/batteries/lg-e66.json")
    e66_all = load_json("examples/battery-models/lg-e66-electrical-v4.json")["parameters"]
    e66_25 = e66_all["temperature_groups"]["25degC"]
    e66_r0 = median_mid_soc_r0(e66_25["soc"], e66_25["r0_ohm"])
    e66_policy = Policy(ROOT / e66_all["split_policy"]["path"], ROOT / e66_all["source"], "lg-e66")
    e66_hppc_path = ROOT / e66_25["sources"][2]["path"]
    e66_tr = read_e66(e66_hppc_path, e66_policy)
    t_e66, i_e66, _, _ = thin_trace(e66_tr["time"], e66_tr["current"], e66_tr["temperature_c"] + 273.15, max_s=60000.0)
    e66_red = reduce_2rc_to_1rc(t_e66, i_e66, e66_r0, e66_25["rc_branches"])

    e66_elec_v2 = deepcopy(laws_v1["lg-e66"]["electrical"])
    e66_elec_v3 = deepcopy(laws_v2["lg-e66"]["electrical"])
    e66_elec_v1 = make_r0_only_law(e66_elec_v2, e66_r0)

    t_e66_w, i_e66_w, meas_e66_w, _ = thin_trace(e66_tr["time"], e66_tr["current"], e66_tr["temperature_c"] + 273.15, max_s=5400.0)
    ck_e66 = compress_linear_profile(t_e66_w, i_e66_w, tol=1e-3)
    res_e66_v1 = run_single_cell_cuda(args.binary, e66_preset, electrical_override=e66_elec_v1, duration_s=float(t_e66_w[-1]), output_interval_s=5.0, initial_k=float(meas_e66_w[0]), bath_k=float(meas_e66_w[0]), bath_h=15.0, current_knots=ck_e66, pouch_broad_face_only=True)
    res_e66_v2 = run_single_cell_cuda(args.binary, e66_preset, electrical_override=e66_elec_v2, duration_s=float(t_e66_w[-1]), output_interval_s=5.0, initial_k=float(meas_e66_w[0]), bath_k=float(meas_e66_w[0]), bath_h=15.0, current_knots=ck_e66, pouch_broad_face_only=True)
    res_e66_v3 = run_single_cell_cuda(args.binary, e66_preset, electrical_override=e66_elec_v3, duration_s=float(t_e66_w[-1]), output_interval_s=5.0, initial_k=float(meas_e66_w[0]), bath_k=float(meas_e66_w[0]), bath_h=15.0, current_knots=ck_e66, pouch_broad_face_only=True)
    dt_w = np.diff(t_e66_w)
    i0w, i1w = i_e66_w[:-1], i_e66_w[1:]
    diw = i1w - i0w
    q_w = np.r_[0.0, np.cumsum(dt_w * 0.5 * (i0w + i1w)) / 3600.0]
    soc_w = np.clip(1.0 + q_w / float(e66_25["c20_discharge_capacity_ah"]), 0.0, 1.0)
    soc_mid = 0.5 * (soc_w[:-1] + soc_w[1:])
    r0_soc_w = np.interp(soc_mid, np.asarray(e66_25["soc"], float), np.asarray(e66_25["r0_ohm"], float))
    e_2rc_soc_w = float(np.sum(r0_soc_w * dt_w * (i0w * i0w + i0w * diw + diw * diw / 3.0)))
    for b in e66_25["rc_branches"]:
        eb, _ = rc_linear_trajectory(t_e66_w, i_e66_w, 1.0, float(b["tau_s"]))
        e_2rc_soc_w += float(b["resistance_ohm"]) * float(np.sum(eb))
    results["lg-e66"] = {
        "electrical_v3": e66_elec_v3,
        "reduction_2rc_to_1rc": e66_red,
        "cuda_5400s_hppc_check": {
            "id": e66_hppc_path.name,
            "split": "fit",
            "reference_2rc_soc_joule_25c_j": e_2rc_soc_w,
            "v1_r0_only_cuda_joule_j": res_e66_v1["joule_j"],
            "v2_1rc_cuda_joule_j": res_e66_v2["joule_j"],
            "v3_1rc_soc_cuda_joule_j": res_e66_v3["joule_j"],
            "v3_max_energy_residual_j": res_e66_v3["max_energy_residual_j"],
            "note": "Cell tested inside liquid-cooled Porsche Taycan module; single-cell convection h unmeasured, so CUDA check verifies 1-RC + R(SOC) vs 2-RC Joule calorimetry and energy conservation.",
        },
    }
    print("E66 done:", e66_red["overpotential_rmse_vs_2rc_mv"], "mV; 5400s Joule 2RC(SOC)=", round(e_2rc_soc_w, 1), "J vs v1=", round(res_e66_v1["joule_j"], 1), "J vs v3=", round(res_e66_v3["joule_j"], 1), "J", flush=True)

    summary = {
        "campaign": "catalog-7cells-cuda-1rc-peltier-soc-20261122-r1",
        "parent_report": "data/model-registry/reports/catalog-7cells-cuda-1rc-20261122.json",
        "laws_artifact": "examples/battery-models/catalog-commercial-1rc-laws-v2.json",
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "final_validation_opened": False,
        "numerical_checks": {
            "mesh_and_dt_refinement": refinement_checks,
        },
        "models": results,
    }
    payload = json.dumps(summary, indent=2) + "\n"
    (out_dir / "report.json").write_text(payload)
    args.registry_report.parent.mkdir(parents=True, exist_ok=True)
    args.registry_report.write_text(payload)
    print(f"\nSaved 7-cell 3D CUDA 1-RC+Peltier+R(SOC) report to {out_dir / 'report.json'} and {args.registry_report}")


if __name__ == "__main__":
    main()
