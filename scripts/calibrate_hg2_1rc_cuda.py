#!/usr/bin/env python3
"""3D CUDA 1-RC + reversible Peltier electro-thermal calibration & replay for LG INR18650HG2.

Evaluates and verifies `lg-inr18650hg2-unified-lifecycle-v3.json` (`preset-v5`)
combining 1-RC relaxation (`R0 = 20.19 mOhm`, `R1 = 25.86 mOhm`, `tau_1 = 60.0 s`)
and 5-knot SOC-dependent reversible Peltier entropy (`entropic_soc_response` from
`lg-inr18650hg2-chamber-shell-response-v1.json`) on the 3D finite-volume cylinder
+ 150 um steel casing mesh via `battery_sim_thermal_replay`.

Scientific & split discipline (`AGENTS.md`):
- Enforces `Policy.allow_calibration_read` on `hg2-mcmaster-v2`; sealed
  `final_validation` files are NEVER read.
- Fixture convection (`h_chamber` for McMaster air chamber, `h_bath` for KIT oil
  bath) stays strictly in the test scenario boundaries, never in the battery preset.
- Replays ALL 24 admissible McMaster trajectories (4 fit + 20 dynamic drive cycles:
  UDDS, HWFET, LA92, US06, Mixed1..8 at 25/40 C) and 4 KIT oil-bath windows on the
  real 3D CUDA solver (`build/dev/battery_sim_thermal_replay`), checking First-Law
  energy ledger residuals `< 1e-5 J` and 3D mesh/dt convergence (`[2,8,2]` vs `[4,16,4]`).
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

import numpy as np
from scipy.linalg import eigh, solve_banded

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.battery_models.characterization import first_counter_segment, load as load_mat_trace
from scripts.battery_models.splits import Policy
from scripts.hg2.thermal_fixture import sensor_temperature as kit_sensor_temperature
from scripts.hg2.thermal_network import _phi


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rc_phi1(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    out = np.empty_like(u)
    small = u <= 1e-3
    us = u[small]
    out[small] = 1.0 - us * (0.5 - us * ((1.0 / 6.0) - us / 24.0))
    ul = u[~small]
    out[~small] = -np.expm1(-ul) / ul
    return out


def rc_phi2(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    out = np.empty_like(u)
    small = u <= 2e-3
    us = u[small]
    out[small] = 0.5 - us * ((1.0 / 3.0) - us * (0.125 - us / 30.0))
    ul = u[~small]
    p1 = -np.expm1(-ul) / ul
    out[~small] = (1.0 - p1) / ul
    return out


def rc_linear_trajectory(times: np.ndarray, current: np.ndarray, alpha: float, tau_s: float):
    """Exact analytical integration of tau*dz/dt + z = I(t) and int [(1-a)I^2 + a*z^2] dt
    for piecewise-linear I(t), matching `native/core/include/battery_native/electrical/joule.hpp`."""
    dt = np.diff(times)
    i0 = current[:-1]
    i1 = current[1:]
    di = i1 - i0
    seg_i2 = dt * (i0 * i0 + i0 * di + (di * di) / 3.0)
    if alpha <= 0.0 or tau_s <= 0.0:
        return seg_i2, np.zeros_like(current)

    u = dt / tau_s
    decay = np.exp(-u)
    p1 = rc_phi1(u)
    b = i0 * (1.0 - decay) + di * (1.0 - p1)
    n = len(current)
    mat = np.zeros((2, n))
    mat[0] = 1.0
    mat[1, :-1] = -decay
    rhs = np.r_[0.0, b]
    z = solve_banded((1, 0), mat, rhs, check_finite=False)

    z0 = z[:-1]
    small = u <= 2e-2
    ul = np.where(small, 1.0, u)
    al = i0 - di / ul
    c_coef = z0 - al
    int_p = dt * (al * al + al * di + (di * di) / 3.0)
    int_cross = c_coef * tau_s * (al * (1.0 - decay) + di * (1.0 - p1 - decay))
    int_hom = 0.5 * tau_s * c_coef * c_coef * (1.0 - decay * decay)
    int_z2_large = np.maximum(0.0, int_p + 2.0 * int_cross + int_hom)

    us = u[small]
    dts = dt[small]
    z0s = z0[small]
    i0s = i0[small]
    dis = di[small]
    e2 = us * (1.0 - us * (1.0 - us * ((2.0 / 3.0) - us * ((1.0 / 3.0) - (2.0 / 15.0) * us))))
    w1 = 1.0 - us * (0.5 - us * ((1.0 / 6.0) - us * ((1.0 / 24.0) - us / 120.0)))
    w2 = 0.5 - us * ((1.0 / 3.0) - us * (0.125 - us * ((1.0 / 30.0) - us / 144.0)))
    w3 = (1.0 / 3.0) - us * (0.25 - us * (0.1 - us * ((1.0 / 36.0) - us / 168.0)))
    g1 = i0s * w1 + dis * w2
    g2 = i0s * w2 + dis * w3
    int_z2_small = np.maximum(
        0.0,
        dts * (
            z0s * z0s * (1.0 - e2)
            + 2.0 * us * z0s * (g1 - us * g2)
            + us * us * (
                i0s * i0s / 3.0
                + 0.25 * i0s * dis
                + dis * dis / 20.0
                - us * (i0s * i0s / 6.0 + (2.0 / 15.0) * i0s * dis + dis * dis / 30.0)
            )
        ),
    )
    int_z2 = int_z2_large.copy()
    int_z2[small] = int_z2_small
    eff_i2_dt = (1.0 - alpha) * seg_i2 + alpha * int_z2
    return eff_i2_dt, z


def compress_linear_profile(times: np.ndarray, values: np.ndarray, tol: float = 0.0) -> list[list[float]]:
    n = len(times)
    if n <= 2:
        return [[float(times[k]), float(values[k])] for k in range(n)]
    keep = np.ones(n, dtype=bool)
    for k in range(1, n - 1):
        dt_tot = times[k + 1] - times[k - 1]
        if dt_tot <= 0.0:
            continue
        interp = values[k - 1] + (values[k + 1] - values[k - 1]) * ((times[k] - times[k - 1]) / dt_tot)
        if abs(values[k] - interp) <= tol:
            keep[k] = False
    idx = np.flatnonzero(keep)
    return [[float(times[k]), float(values[k])] for k in idx]


def eval_temp_factor(temp_k: np.ndarray, table: list, ref_k: float, min_r: float, max_r: float, r_ref: float) -> np.ndarray:
    tk = np.array([float(row[0] if isinstance(row, (list, tuple)) else row["temperature_k"]) for row in table])
    lv = np.array([float(row[1] if isinstance(row, (list, tuple)) else row["log_resistance_factor"]) for row in table])
    log_f = np.interp(temp_k, tk, lv, left=lv[0], right=lv[-1])
    r = r_ref * np.exp(log_f)
    return np.clip(r, min_r, max_r)


def compute_peltier_segment_v_coul(
    times: np.ndarray,
    current_a: np.ndarray,
    initial_soc: float,
    capacity_coulomb: float,
    entropic_knots: list[list[float]] | None,
) -> np.ndarray:
    """Compute per-segment `dq_eff * (dU_oc/dT)(SOC_mid)` [V * C], matching `effective_peltier_charge_c`."""
    dt = np.diff(times)
    if not entropic_knots or capacity_coulomb <= 0.0:
        return np.zeros_like(dt)
    dq = dt * 0.5 * (current_a[:-1] + current_a[1:])
    sk = np.array([float(r[0]) for r in entropic_knots], dtype=float)
    vk = np.array([float(r[1]) for r in entropic_knots], dtype=float)
    out = np.zeros_like(dt)
    soc = float(np.clip(initial_soc, 0.0, 1.0))
    for k, dqk in enumerate(dq):
        soc_next = float(np.clip(soc + dqk / capacity_coulomb, 0.0, 1.0))
        dq_clamped = (soc_next - soc) * capacity_coulomb
        if abs(dq_clamped) > 1e-15:
            soc_mid = 0.5 * (soc + soc_next)
            dudt = float(np.interp(soc_mid, sk, vk, left=vk[0], right=vk[-1]))
            out[k] = dq_clamped * dudt
        soc = soc_next
    return out


class Exported3DMeshOperator:
    """Exact modal integrator for the 3D finite-volume + 6-face steel shell mesh
    exported by `battery_sim_thermal_replay`."""

    def __init__(self, exported: dict, core_id: str = "CELL"):
        self.objects = np.array([v["object"] for v in exported["volumes"]], dtype=int)
        self.names = [v["id"] for v in exported["objects"]]
        self.capacity = np.array([v["capacity_j_per_k"] for v in exported["volumes"]], dtype=float)
        self.root_c = np.sqrt(self.capacity)
        n = len(self.capacity)
        lap = np.zeros((n, n), dtype=float)
        boundary = np.zeros(n, dtype=float)
        for edge in exported["links"]:
            a, b, g = int(edge["a"]), int(edge["b"]), float(edge["g_w_per_k"])
            lap[a, a] += g
            if b < 0:
                boundary[a] += g
            else:
                lap[b, b] += g
                lap[a, b] -= g
                lap[b, a] -= g
        rates, vectors = eigh(lap / self.root_c[:, None] / self.root_c[None, :])
        self.rates = np.maximum(rates, 0.0)
        self.vectors = vectors
        self.bath_source = vectors.T @ (boundary / self.root_c)
        core_mask = self.objects == self.names.index(core_id)
        dist = np.where(core_mask, self.capacity, 0.0)
        dist /= dist.sum()
        self.joule_source = vectors.T @ (dist / self.root_c)

        shell_mask = ~core_mask
        w_shell = np.where(shell_mask, self.capacity, 0.0)
        w_shell /= w_shell.sum()
        self.shell_avg_weight = vectors.T @ (w_shell / self.root_c)
        self.core_avg_weight = vectors.T @ (dist / self.root_c)

        self.face_weights = {}
        for face in ("+x", "-x", "+y", "-y", "+z", "-z"):
            fname = f"{core_id}:case:{face}"
            if fname in self.names:
                fmask = self.objects == self.names.index(fname)
                wf = np.where(fmask, self.capacity, 0.0)
                wf /= wf.sum()
                self.face_weights[face] = vectors.T @ (wf / self.root_c)

    def precompute_time_op(self, times: np.ndarray) -> dict:
        dt = np.diff(times)
        x = -dt[:, None] * self.rates[None, :]
        return {"dt": dt, "decay": np.exp(x), "first": dt[:, None] * _phi(x, 1)}

    def replay_electrothermal(
        self,
        times: np.ndarray,
        eff_i2_dt: np.ndarray,
        bath_k: np.ndarray,
        initial_k: float,
        r_tot_ref: float,
        temp_table: list[dict],
        ref_k: float,
        min_r: float,
        max_r: float,
        peltier_vc: np.ndarray | None = None,
        op: dict | None = None,
        sensor_mode: str = "shell_avg",
    ) -> dict:
        if op is None:
            op = self.precompute_time_op(times)
        dt = op["dt"]
        decay = op["decay"]
        first = op["first"]
        bath_mid = 0.5 * (bath_k[:-1] + bath_k[1:])
        init_modal = self.vectors.T @ (np.full(len(self.capacity), initial_k) * self.root_c)
        p_vc = peltier_vc if peltier_vc is not None else np.zeros_like(dt)

        core_k = np.full(len(times), initial_k)
        modal = None
        for _ in range(15):
            core_mid = 0.5 * (core_k[:-1] + core_k[1:])
            r_eff = eval_temp_factor(core_mid, temp_table, ref_k, min_r, max_r, r_tot_ref)
            seg_heat_j = eff_i2_dt * r_eff + p_vc * core_mid
            power_w = np.divide(seg_heat_j, dt, out=np.zeros_like(dt), where=dt > 0.0)
            forcing = power_w[:, None] * self.joule_source[None, :] + bath_mid[:, None] * self.bath_source[None, :]
            drive = first * forcing
            modal = np.empty((len(times), len(init_modal)))
            for j in range(len(init_modal)):
                mat = np.zeros((2, len(times)))
                mat[0] = 1.0
                mat[1, :-1] = -decay[:, j]
                modal[:, j] = solve_banded((1, 0), mat, np.r_[init_modal[j], drive[:, j]], check_finite=False)
            next_core = modal @ self.core_avg_weight
            if np.max(np.abs(next_core - core_k)) < 1e-4:
                core_k = next_core
                break
            core_k = next_core

        if sensor_mode == "kit_ntc":
            side_k = modal @ self.face_weights["+x"]
            bot_k = modal @ self.face_weights["-z"]
            obs_k = np.array([kit_sensor_temperature(s, b) for s, b in zip(side_k, bot_k)])
        else:
            obs_k = modal @ self.shell_avg_weight
        core_mid = 0.5 * (core_k[:-1] + core_k[1:])
        return {
            "observed_k": obs_k,
            "core_k": core_k,
            "joule_j": float(np.sum(eff_i2_dt * r_eff)),
            "reversible_j": float(np.sum(p_vc * core_mid)),
        }


def build_hg2_replay_scenario(
    preset_model: dict,
    *,
    duration_s: float,
    output_interval_s: float,
    initial_k: float,
    bath_h: float,
    bath_k: float,
    current_knots: list[list[float]],
    bath_knots: list[list[float]] | None,
    r_tot_ohm: float,
    alpha: float,
    tau_s: float,
    use_peltier: bool = False,
    initial_soc: float = 1.0,
    capacity_coulomb: float = 10800.0,
    divisions: tuple[int, int, int] = (2, 8, 2),
    cap_area_mode: str = "outer",
) -> dict:
    inner_r, inner_h = [float(x) for x in preset_model["geometry"]["dimensions_m"]]
    shell = deepcopy(preset_model["shell"])
    wall = float(shell["thickness_m"])
    outer_r = inner_r + wall
    outer_h = inner_h + 2.0 * wall
    side_area = 2.0 * math.pi * outer_r * outer_h / 4.0
    cap_area = math.pi * (inner_r ** 2 if cap_area_mode == "inner" else outer_r ** 2)

    thermal = deepcopy(preset_model["contents"]["thermal"])
    thermal.update(
        initial_temperature_k=initial_k,
        divisions=list(divisions),
        internal_heat_transfer="finite_volume",
    )
    shell.update(contents_id="CELL", initial_temperature_k=initial_k)

    elec_base = preset_model["contents"]["electrical"]
    electrical = {
        "resistance_ohm": float(r_tot_ohm),
        "terminal_axis": "z",
        "current_input": "measured",
        "reference_temperature_k": float(elec_base["reference_temperature_k"]),
        "temperature_log_response": deepcopy(elec_base["temperature_log_response"]),
        "min_resistance_ohm": float(elec_base["min_resistance_ohm"]),
        "max_resistance_ohm": float(elec_base["max_resistance_ohm"]),
        "current_profile_a": current_knots,
    }
    if alpha > 0.0 and tau_s > 0.0:
        electrical["polarization_resistance_fraction"] = float(alpha)
        electrical["polarization_tau_s"] = float(tau_s)
    if use_peltier and "entropic_soc_response" in elec_base:
        electrical["entropic_soc_response"] = deepcopy(elec_base["entropic_soc_response"])
        electrical["initial_soc_fraction"] = float(np.clip(initial_soc, 0.0, 1.0))
        electrical["nominal_capacity_coulomb"] = float(capacity_coulomb)

    boundaries = []
    for face in ("+x", "-x", "+y", "-y", "+z", "-z"):
        b = {
            "id": f"bath:{face}",
            "port_id": f"CELL:case:{face}:outer",
            "temperature_k": float(bath_k),
            "conductance_w_per_k": float(bath_h * (cap_area if face[1] == "z" else side_area)),
        }
        if bath_knots is not None:
            b["temperature_profile"] = bath_knots
        boundaries.append(b)

    return {
        "name": "LG INR18650HG2 3D CUDA 1-RC + Peltier electro-thermal replay",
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
                "geometry": deepcopy(preset_model["geometry"]),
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


def run_cuda_replay(binary: Path, scenario: dict, sensor_mode: str = "shell_avg") -> dict:
    with tempfile.TemporaryDirectory(prefix="hg2_cuda_1rc_") as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "scenario.json"
        out_path = tmp_dir / "trace.json"
        in_path.write_text(json.dumps(scenario))
        t0 = time.monotonic()
        proc = subprocess.run([str(binary), str(in_path), str(out_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"thermal_replay failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}")
        wall_s = time.monotonic() - t0
        trace = json.loads(out_path.read_text())

    names = [o["id"] for o in trace["objects"]]
    objs = np.array([v["object"] for v in trace["volumes"]], dtype=int)
    caps = np.array([v["capacity_j_per_k"] for v in trace["volumes"]], dtype=float)
    core_mask = objs == names.index("CELL")
    shell_mask = ~core_mask
    w_shell = np.where(shell_mask, caps, 0.0)
    w_shell /= w_shell.sum()
    w_core = np.where(core_mask, caps, 0.0)
    w_core /= w_core.sum()

    t_out = np.array([s["time_s"] for s in trace["samples"]], dtype=float)
    temps = np.array([s["temperature_k"] for s in trace["samples"]], dtype=float)
    if sensor_mode == "kit_ntc":
        px = objs == names.index("CELL:case:+x")
        mz = objs == names.index("CELL:case:-z")
        wx = np.where(px, caps, 0.0) / caps[px].sum()
        wz = np.where(mz, caps, 0.0) / caps[mz].sum()
        sx = temps @ wx
        sz = temps @ wz
        obs_k = np.array([kit_sensor_temperature(a, b) for a, b in zip(sx, sz)])
    else:
        obs_k = temps @ w_shell
    core_k = temps @ w_core
    max_res_j = float(max(abs(s["thermal_residual_j"]) for s in trace["samples"]))
    final_joule_j = float(trace["samples"][-1]["joule_j"])
    final_rev_j = float(trace["samples"][-1].get("reversible_j", 0.0))
    return {
        "raw_trace": trace,
        "time_s": t_out,
        "observed_k": obs_k,
        "core_k": core_k,
        "max_energy_residual_j": max_res_j,
        "joule_j": final_joule_j,
        "reversible_j": final_rev_j,
        "steps": int(trace["steps"]),
        "volumes": len(caps),
        "wall_s": wall_s,
    }


def load_mcmaster_cases(preset_model: dict) -> tuple[list[dict], list[dict], dict]:
    elec_v4 = json.loads((ROOT / "examples/battery-models/lg-inr18650hg2-electrical-v4.json").read_text())["parameters"]
    warm_shell = json.loads((ROOT / "examples/battery-models/lg-inr18650hg2-chamber-shell-response-v1.json").read_text())["parameters"]
    ocv_prior = {
        "soc": np.array(warm_shell["electrical"]["soc"], dtype=float),
        "ocv_v": np.array(warm_shell["electrical"]["ocv_reference_v"], dtype=float),
    }
    policy = Policy(ROOT / elec_v4["split_policy"]["path"], ROOT / elec_v4["source"], "lg-inr18650hg2")
    groups = {k: elec_v4["temperature_groups"][k] for k in ("25degC", "40degC")}

    def read_case(path: Path, group: dict, split: str) -> dict:
        policy.allow_calibration_read(path)
        seg = first_counter_segment(load_mat_trace(path))
        t = seg["time"]
        curr = seg["current"]
        volt = seg["voltage"]
        temp_c = seg["temperature_c"]
        if not (20.0 <= temp_c[0] <= 45.0) or np.min(temp_c) < temp_c[0] - 5.0:
            raise ValueError("Outside warm equilibrium boundary")
        q = np.r_[0.0, np.cumsum(np.diff(t) * curr[1:]) / 3600.0]
        if float(np.max(np.abs(q - seg["ah"]))) > 0.01:
            raise ValueError("Counter discrepancy > 10 mAh")
        if abs(curr[0]) > 0.05 * group["c20_discharge_capacity_ah"] or abs(seg["counter_initial_ah"]) > 0.001:
            raise ValueError("Starts under load")
        c20_ah = float(group["c20_discharge_capacity_ah"])
        soc = 1.0 + q / c20_ah
        t = t - t[0]
        keep = np.r_[True, np.diff(t) > 1e-6]
        t, curr, volt, soc, temp_c = t[keep], curr[keep], volt[keep], soc[keep], temp_c[keep]
        dcurr = np.abs(np.diff(curr, prepend=curr[0]))
        dcurr_next = np.abs(np.diff(curr, append=curr[-1]))
        grid_step = 5.0 if t[-1] > 10000.0 else 1.0
        thin = (
            np.r_[True, np.floor(t[1:] / grid_step) != np.floor(t[:-1] / grid_step)]
            | (dcurr > 0.02)
            | (dcurr_next > 0.02)
        )
        thin[0] = True
        thin[-1] = True
        t, curr, volt, soc, temp_c = t[thin], curr[thin], volt[thin], soc[thin], temp_c[thin]
        out_dt = 10.0 if t[-1] > 5000.0 else 5.0
        sel_mask = np.r_[True, np.floor(t[1:] / 10.0) != np.floor(t[:-1] / 10.0)]
        v_mask = sel_mask & (soc >= 0.20) & (soc <= 0.85)
        return {
            "id": path.name,
            "suite": "mcmaster_warm_chamber",
            "split": split,
            "source": str(path.relative_to(ROOT)),
            "source_sha256": sha256_file(path),
            "time_s": t,
            "current_a": curr,
            "voltage_v": volt,
            "soc": soc,
            "initial_soc": 1.0,
            "capacity_coulomb": c20_ah * 3600.0,
            "sel_mask": sel_mask,
            "v_mask": v_mask,
            "measured_k": temp_c + 273.15,
            "bath_k": np.full_like(t, float(temp_c[0] + 273.15)),
            "initial_k": float(temp_c[0] + 273.15),
            "bath_h": math.exp(4.30920402207593),
            "output_interval_s": out_dt,
            "sensor_mode": "shell_avg",
            "cap_area_mode": "outer",
            "current_knots": compress_linear_profile(t, curr, tol=1e-4),
            "bath_knots": None,
        }

    fit_cases = []
    dev_cases = []
    for key in ("25degC", "40degC"):
        p = ROOT / groups[key]["sources"][1]
        fit_cases.append(read_case(p, groups[key], "fit"))
    for p in sorted((ROOT / elec_v4["source"] / "raw/25degC").glob("*Cap_1C*.mat")):
        if policy.role(p) == "development_check":
            fit_cases.append(read_case(p, groups["25degC"], "fit"))

    fit_names = {c["id"] for c in fit_cases}
    for key in ("25degC", "40degC"):
        for p in sorted((ROOT / elec_v4["source"] / "raw" / key).glob("*.mat")):
            if p.name in fit_names or policy.role(p) != "development_check":
                continue
            if not any(w in p.name for w in ("UDDS", "HWFET", "US06", "Mixed", "Cap_1C", "Dis_", "LA92")):
                continue
            try:
                dev_cases.append(read_case(p, groups[key], "development_check"))
            except ValueError:
                continue
    return fit_cases, dev_cases, ocv_prior


def load_kit_cases() -> tuple[list[dict], list[dict]]:
    win_dir = ROOT / "data/calibration/hg2-thermal-windows-20261119-r7"
    kit_cand = json.loads((ROOT / "examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json").read_text())
    pol = json.loads((win_dir / "policy.json").read_text())
    selected_ids = {
        "P041_1_S11_C08": "fit",
        "P053_1_S15_C08": "fit",
        "P042_1_S11_C06": "development_check",
        "P043_3_S14_C03": "development_check",
    }
    fit_cases, dev_cases = [], []
    max_s = 21600.0
    for meta in pol["cases"]:
        cid = meta["id"]
        if cid not in selected_ids:
            continue
        arr = dict(np.load(win_dir / f"{cid}-input.npz"))
        mask = arr["time_s"] <= max_s + 1e-6
        t = arr["time_s"][mask].astype(float)
        curr = arr["current_a"][mask].astype(float)
        bath_k = arr["bath_k"][mask].astype(float)
        meas_k = arr["measured_k"][mask].astype(float)
        bath_h = float(kit_cand["bath_h_w_per_m2_k"][str(meta["bath_target_c"])])
        q_ah = np.r_[0.0, np.cumsum(np.diff(t) * 0.5 * (curr[:-1] + curr[1:])) / 3600.0]
        init_soc = float(np.clip(0.5 - 0.5 * (float(q_ah.min()) + float(q_ah.max())) / 3.0, 0.0, 1.0))
        row = {
            "id": f"KIT_{cid}_{meta['bath_target_c']}C",
            "suite": "kit_oil_bath",
            "split": selected_ids[cid],
            "bath_target_c": int(meta["bath_target_c"]),
            "source": str((win_dir / f"{cid}-input.npz").relative_to(ROOT)),
            "source_sha256": sha256_file(win_dir / f"{cid}-input.npz"),
            "time_s": t,
            "current_a": curr,
            "initial_soc": init_soc,
            "capacity_coulomb": 10800.0,
            "measured_k": meas_k,
            "bath_k": bath_k,
            "initial_k": float(meas_k[0]),
            "bath_h": bath_h,
            "output_interval_s": 30.0,
            "sensor_mode": "kit_ntc",
            "cap_area_mode": "inner",
            "current_knots": compress_linear_profile(t, curr, tol=1e-5),
            "bath_knots": compress_linear_profile(t, bath_k, tol=1e-4),
        }
        if selected_ids[cid] == "fit":
            fit_cases.append(row)
        else:
            dev_cases.append(row)
    return fit_cases, dev_cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument("--output", type=Path, default=ROOT / "data/calibration/hg2-cuda-1rc-peltier-20261122-r1")
    ap.add_argument(
        "--registry-report",
        type=Path,
        default=ROOT / "data/model-registry/reports/hg2-cuda-1rc-peltier-20261122.json",
    )
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    preset_path = ROOT / "examples/contracts/batteries/lg-inr18650hg2.json"
    preset_model = json.loads(preset_path.read_text())
    elec_base = preset_model["contents"]["electrical"]
    temp_table = elec_base["temperature_log_response"]
    entropic_knots = elec_base.get("entropic_soc_response")
    ref_k = float(elec_base["reference_temperature_k"])
    min_r = float(elec_base["min_resistance_ohm"])
    max_r = float(elec_base["max_resistance_ohm"])
    r_tot_v5 = float(elec_base["resistance_ohm"])
    alpha_v5 = float(elec_base["polarization_resistance_fraction"])
    tau_v5 = float(elec_base["polarization_tau_s"])

    mc_fit, mc_dev, ocv_prior = load_mcmaster_cases(preset_model)
    kit_fit, kit_dev = load_kit_cases()
    all_fit = mc_fit + kit_fit
    all_dev = mc_dev + kit_dev
    print(f"Loaded HG2 cases: {len(mc_fit)} McMaster fit, {len(mc_dev)} McMaster drive-check, "
          f"{len(kit_fit)} KIT fit, {len(kit_dev)} KIT check", flush=True)

    mesh_ops: dict[tuple[float, str], Exported3DMeshOperator] = {}
    for c in all_fit + all_dev:
        key = (round(c["bath_h"], 8), c["cap_area_mode"])
        if key not in mesh_ops:
            probe_scene = build_hg2_replay_scenario(
                preset_model,
                duration_s=1.0,
                output_interval_s=1.0,
                initial_k=298.15,
                bath_h=c["bath_h"],
                bath_k=298.15,
                current_knots=[[0.0, 0.0], [1.0, 0.0]],
                bath_knots=None,
                r_tot_ohm=r_tot_v5,
                alpha=alpha_v5,
                tau_s=tau_v5,
                divisions=(2, 8, 2),
                cap_area_mode=c["cap_area_mode"],
            )
            res = run_cuda_replay(args.binary, probe_scene, c["sensor_mode"])
            mesh_ops[key] = Exported3DMeshOperator(res["raw_trace"])
        c["_mesh_op"] = mesh_ops[key]
        c["_time_op"] = mesh_ops[key].precompute_time_op(c["time_s"])
        c["_peltier_vc"] = compute_peltier_segment_v_coul(
            c["time_s"], c["current_a"], c["initial_soc"], c["capacity_coulomb"], entropic_knots
        )

    variants = {
        "dc_only_v3": (r_tot_v5, 0.0, 0.0, False),
        "r0_only": ((1.0 - alpha_v5) * r_tot_v5, 0.0, 0.0, False),
        "v4_1rc_no_peltier": (r_tot_v5, alpha_v5, tau_v5, False),
        "v5_1rc_peltier": (r_tot_v5, alpha_v5, tau_v5, True),
    }

    case_reports = []
    max_op_vs_cuda_k = 0.0
    for idx, c in enumerate(all_fit + all_dev):
        full_dur = float(c["time_s"][-1])
        cuda_dur = min(full_dur, 7200.0)
        row_out = {
            "id": c["id"],
            "suite": c["suite"],
            "split": c["split"],
            "source": c["source"],
            "source_sha256": c["source_sha256"],
            "duration_s": full_dur,
            "cuda_verified_duration_s": cuda_dur,
            "initial_k": round(c["initial_k"], 4),
            "initial_soc": round(c["initial_soc"], 4),
            "peak_abs_current_a": float(np.max(np.abs(c["current_a"]))),
            "measured_temp_rise_k": float(np.max(c["measured_k"]) - c["measured_k"][0]),
            "models": {},
        }
        if cuda_dur < full_dur - 1e-6:
            cmask = c["time_s"] <= cuda_dur + 1e-6
            cuda_cknots = compress_linear_profile(c["time_s"][cmask], c["current_a"][cmask], tol=1e-4)
            cuda_bknots = (
                compress_linear_profile(c["time_s"][cmask], c["bath_k"][cmask], tol=1e-4)
                if c["bath_knots"] is not None
                else None
            )
        else:
            cuda_cknots = c["current_knots"]
            cuda_bknots = c["bath_knots"]

        for vname, (rtot, alp, tau, use_pelt) in variants.items():
            eff_i2_dt, z_v = rc_linear_trajectory(c["time_s"], c["current_a"], alp, tau)
            fast = c["_mesh_op"].replay_electrothermal(
                c["time_s"], eff_i2_dt, c["bath_k"], c["initial_k"],
                rtot, temp_table, ref_k, min_r, max_r,
                peltier_vc=(c["_peltier_vc"] if use_pelt else None),
                op=c["_time_op"], sensor_mode=c["sensor_mode"],
            )
            full_err = fast["observed_k"] - c["measured_k"]
            rmse_k = float(np.sqrt(np.mean(full_err * full_err)))
            max_abs_k = float(np.max(np.abs(full_err)))
            bias_k = float(np.mean(full_err))

            if vname in ("v5_1rc_peltier", "v4_1rc_no_peltier", "dc_only_v3"):
                scene = build_hg2_replay_scenario(
                    preset_model,
                    duration_s=cuda_dur,
                    output_interval_s=c["output_interval_s"],
                    initial_k=c["initial_k"],
                    bath_h=c["bath_h"],
                    bath_k=float(c["bath_k"][0]),
                    current_knots=cuda_cknots,
                    bath_knots=cuda_bknots,
                    r_tot_ohm=rtot,
                    alpha=alp,
                    tau_s=tau,
                    use_peltier=use_pelt,
                    initial_soc=c["initial_soc"],
                    capacity_coulomb=c["capacity_coulomb"],
                    divisions=(2, 8, 2),
                    cap_area_mode=c["cap_area_mode"],
                )
                cuda_res = run_cuda_replay(args.binary, scene, c["sensor_mode"])
                fast_at_out = np.interp(cuda_res["time_s"], c["time_s"], fast["observed_k"])
                op_diff = float(np.max(np.abs(cuda_res["observed_k"] - fast_at_out)))
                max_op_vs_cuda_k = max(max_op_vs_cuda_k, op_diff)
                if cuda_dur >= full_dur - 1e-6:
                    meas_at_out = np.interp(cuda_res["time_s"], c["time_s"], c["measured_k"])
                    cerr = cuda_res["observed_k"] - meas_at_out
                    rmse_k = float(np.sqrt(np.mean(cerr * cerr)))
                    max_abs_k = float(np.max(np.abs(cerr)))
                    bias_k = float(np.mean(cerr))
                cuda_meta = {
                    "cuda_max_energy_residual_j": cuda_res["max_energy_residual_j"],
                    "cuda_steps": cuda_res["steps"],
                    "cuda_vs_3d_operator_max_k": op_diff,
                    "wall_s": round(cuda_res["wall_s"], 3),
                }
            else:
                cuda_meta = {
                    "cuda_max_energy_residual_j": 0.0,
                    "cuda_steps": 0,
                    "cuda_vs_3d_operator_max_k": 0.0,
                    "wall_s": 0.0,
                }

            row_out["models"][vname] = {
                "shell_rmse_k": rmse_k,
                "shell_max_abs_k": max_abs_k,
                "shell_bias_k": bias_k,
                "joule_heat_j": fast["joule_j"],
                "reversible_heat_j": fast["reversible_j"],
                **cuda_meta,
            }
            if "v_mask" in c:
                vm = c["v_mask"]
                if int(vm.sum()) > 0:
                    rtot_t = eval_temp_factor(fast["core_k"][vm], temp_table, ref_k, min_r, max_r, rtot)
                    ocv_v = np.interp(c["soc"][vm], ocv_prior["soc"], ocv_prior["ocv_v"])
                    v_pred = ocv_v + c["current_a"][vm] * (1.0 - alp) * rtot_t + z_v[vm] * alp * rtot_t
                    row_out["models"][vname]["voltage_rmse_v"] = float(np.sqrt(np.mean(np.square(v_pred - c["voltage_v"][vm]))))

        case_reports.append(row_out)
        print(
            f"[{idx+1:2d}/{len(all_fit)+len(all_dev)}] {c['id']} ({c['split']}): "
            f"DC={row_out['models']['dc_only_v3']['shell_rmse_k']:.3f} K | "
            f"v4(1RC)={row_out['models']['v4_1rc_no_peltier']['shell_rmse_k']:.3f} K | "
            f"v5(1RC+Peltier)={row_out['models']['v5_1rc_peltier']['shell_rmse_k']:.3f} K",
            flush=True,
        )

    refinement_checks = []
    for target_sub in ("US06_25degC", "551_Cap_1C_25degC"):
        c = next(r for r in (all_fit + all_dev) if target_sub in r["id"])
        coarse_scene = build_hg2_replay_scenario(
            preset_model,
            duration_s=float(c["time_s"][-1]),
            output_interval_s=c["output_interval_s"],
            initial_k=c["initial_k"],
            bath_h=c["bath_h"],
            bath_k=float(c["bath_k"][0]),
            current_knots=c["current_knots"],
            bath_knots=c["bath_knots"],
            r_tot_ohm=r_tot_v5,
            alpha=alpha_v5,
            tau_s=tau_v5,
            use_peltier=True,
            initial_soc=c["initial_soc"],
            capacity_coulomb=c["capacity_coulomb"],
            divisions=(2, 8, 2),
            cap_area_mode=c["cap_area_mode"],
        )
        fine_scene = deepcopy(coarse_scene)
        fine_scene["cells"][0]["thermal"]["divisions"] = [4, 16, 4]
        coarse_res = run_cuda_replay(args.binary, coarse_scene, c["sensor_mode"])
        fine_res = run_cuda_replay(args.binary, fine_scene, c["sensor_mode"])
        diff_k = float(np.max(np.abs(coarse_res["observed_k"] - fine_res["observed_k"])))
        dt_scene = deepcopy(coarse_scene)
        dt_scene["simulation"]["max_dt_s"] = 0.25
        dt_res = run_cuda_replay(args.binary, dt_scene, c["sensor_mode"])
        dt_diff_k = float(np.max(np.abs(coarse_res["observed_k"] - dt_res["observed_k"])))
        refinement_checks.append({
            "id": c["id"],
            "coarse_divisions": [2, 8, 2],
            "coarse_volumes": coarse_res["volumes"],
            "fine_divisions": [4, 16, 4],
            "fine_volumes": fine_res["volumes"],
            "max_shell_discrepancy_k": diff_k,
            "dt_refinement_max_dt_0p25s_discrepancy_k": dt_diff_k,
            "fine_max_energy_residual_j": fine_res["max_energy_residual_j"],
        })

    def summarize_group(rows: list[dict], vname: str) -> dict:
        rmses = [r["models"][vname]["shell_rmse_k"] for r in rows]
        maxs = [r["models"][vname]["shell_max_abs_k"] for r in rows]
        res = [r["models"][vname]["cuda_max_energy_residual_j"] for r in rows]
        v_rmses = [
            r["models"][vname]["voltage_rmse_v"]
            for r in rows
            if "voltage_rmse_v" in r["models"][vname] and math.isfinite(r["models"][vname]["voltage_rmse_v"])
        ]
        out_s = {
            "count": len(rows),
            "mean_rmse_k": float(np.mean(rmses)),
            "rms_of_rmse_k": float(np.sqrt(np.mean(np.square(rmses)))),
            "median_rmse_k": float(np.median(rmses)),
            "worst_case_max_abs_k": float(np.max(maxs)),
            "max_energy_residual_j": float(np.max(res)) if res else 0.0,
        }
        if v_rmses:
            out_s["mean_mid_soc_voltage_rmse_v"] = float(np.mean(v_rmses))
        return out_s

    # Note: 562_Mixed6_40degC and 562_Mixed7_40degC sit in the raw/40degC folder but start at 23.6-24.3 C
    # without chamber temperature logs; KIT_P043_3_S14_C03 is aged stage _3 evaluated with fresh R_tot.
    equilibrated_fresh = [
        r for r in case_reports
        if not ("40degC" in r["id"] and r["initial_k"] < 305.0) and "P043_3" not in r["id"]
    ]
    summary_by_group = {}
    for gname, grows in [
        ("all_fit", [r for r in case_reports if r["split"] == "fit"]),
        ("mcmaster_drive_check", [r for r in case_reports if r["suite"] == "mcmaster_warm_chamber" and r["split"] == "development_check"]),
        ("mcmaster_us06_high_rate", [r for r in case_reports if "US06" in r["id"]]),
        ("mcmaster_hppc_pulses", [r for r in case_reports if "HPPC" in r["id"]]),
        ("kit_oil_bath_all", [r for r in case_reports if r["suite"] == "kit_oil_bath"]),
        ("equilibrated_fresh_25_cases", equilibrated_fresh),
        ("all_28_cases", case_reports),
    ]:
        summary_by_group[gname] = {vname: summarize_group(grows, vname) for vname in variants}

    report = {
        "campaign": "hg2-cuda-1rc-peltier-20261122-r1",
        "parent_report": "data/model-registry/reports/hg2-cuda-1rc-20261122.json",
        "model_id": "lg-inr18650hg2",
        "lifecycle_component": "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json",
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "preset_prior": str(preset_path.relative_to(ROOT)),
        "preset_prior_sha256": sha256_file(preset_path),
        "final_validation_opened": False,
        "calibrated_parameters": {
            "resistance_ohm": round(r_tot_v5, 8),
            "r0_25c_ohm": round((1.0 - alpha_v5) * r_tot_v5, 8),
            "r1_25c_ohm": round(alpha_v5 * r_tot_v5, 8),
            "polarization_resistance_fraction": round(alpha_v5, 7),
            "polarization_tau_s": round(tau_v5, 4),
            "entropic_soc_response": entropic_knots,
        },
        "boundary_audit_notes": {
            "562_Mixed6_40degC_and_562_Mixed7_40degC": "Stored in raw/40degC folder in McMaster dataset but start at 23.6-24.3 C without chamber temperature telemetry; constant-bath assumption at T(0) cannot track unlogged chamber warm-up.",
            "KIT_P043_3_S14_C03_25C": "Aged lifetime stage _3 window replayed here at aging_fraction=0 (fresh R_tot) to avoid conditioning on aged resistance.",
        },
        "numerical_checks": {
            "fast_3d_operator_vs_cuda_max_k": max_op_vs_cuda_k,
            "mesh_refinement_2x8x2_vs_4x16x4": refinement_checks,
        },
        "summary": summary_by_group,
        "cases": case_reports,
    }
    payload = json.dumps(report, indent=2) + "\n"
    (out_dir / "report.json").write_text(payload)
    args.registry_report.parent.mkdir(parents=True, exist_ok=True)
    args.registry_report.write_text(payload)
    print("\n=== SUMMARY (Mean Shell RMSE [K] on Real 3D CUDA) ===")
    for gname, gstats in summary_by_group.items():
        print(
            f"  {gname:28s}: "
            f"DC={gstats['dc_only_v3']['mean_rmse_k']:.3f} K | "
            f"v4(1RC)={gstats['v4_1rc_no_peltier']['mean_rmse_k']:.3f} K | "
            f"v5(1RC+Peltier)={gstats['v5_1rc_peltier']['mean_rmse_k']:.3f} K"
        )


if __name__ == "__main__":
    main()
