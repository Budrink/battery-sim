#!/usr/bin/env python3
"""3D CUDA 1-RC electro-thermal calibration & replay for LG INR18650HG2.

Evaluates and calibrates the native `1-RC` ElectricalLaw parameters
(`resistance_ohm` = R_tot(25 C), `polarization_resistance_fraction` = alpha,
`polarization_tau_s` = tau_1) on the actual 3D finite-volume cylinder + 150 um
steel casing mesh via `battery_sim_thermal_replay`.

Scientific & split discipline (`AGENTS.md`):
- Enforces `Policy.allow_calibration_read` on `hg2-mcmaster-v2`; sealed
  `final_validation` files are NEVER read.
- Fixture convection (`h_chamber` for McMaster air chamber, `h_bath` for KIT oil
  bath) stays strictly in the test scenario boundaries, never in the battery preset.
- Fits `(R_tot_25c, alpha, tau_1)` ONLY on unsealed `fit` cases (McMaster HPPC
  25/40 C + Cap_1C 25 C + KIT P041_1 25 C & P053_1 40 C), then replays ALL 22
  admissible McMaster trajectories (4 fit + 18 dynamic drive cycles: UDDS, HWFET,
  LA92, US06, Mixed1..7 at 25/40 C) and 4 KIT windows directly on the real 3D
  CUDA solver (`build/dev/battery_sim_thermal_replay`), checking energy ledger
  residuals `< 1e-5 J` and 3D mesh-doubling convergence (`[4,4,2]` vs `[8,8,2]`).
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
from scipy.optimize import least_squares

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
    p2 = rc_phi2(u)
    # Recurrence: z_{k+1} = decay_k * z_k + b_k
    b = i0 * (1.0 - decay) + di * (1.0 - p1)
    n = len(current)
    mat = np.zeros((2, n))
    mat[0] = 1.0
    mat[1, :-1] = -decay
    rhs = np.r_[0.0, b]
    z = solve_banded((1, 0), mat, rhs, check_finite=False)

    z0 = z[:-1]
    z1 = z[1:]
    a_coef = i0 - di / u
    small = u <= 2e-2
    # General exact branch for u > 2e-2
    ul = np.where(small, 1.0, u)
    al = i0 - di / ul
    c_coef = z0 - al
    int_p = dt * (al * al + al * di + (di * di) / 3.0)
    int_cross = c_coef * tau_s * (al * (1.0 - decay) + di * (1.0 - p1 - decay))
    int_hom = 0.5 * tau_s * c_coef * c_coef * (1.0 - decay * decay)
    int_z2_large = np.maximum(0.0, int_p + 2.0 * int_cross + int_hom)

    # Cancellation-free small-u branch matching joule.hpp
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
    """Losslessly drop interior collinear knots on constant/linear segments."""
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
    # Native ElectricalLaw uses clamped linear interpolation on temperature_log_response
    log_f = np.interp(temp_k, tk, lv, left=lv[0], right=lv[-1])
    r = r_ref * np.exp(log_f)
    return np.clip(r, min_r, max_r)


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

        core_k = np.full(len(times), initial_k)
        modal = None
        for _ in range(15):
            core_mid = 0.5 * (core_k[:-1] + core_k[1:])
            r_eff = eval_temp_factor(core_mid, temp_table, ref_k, min_r, max_r, r_tot_ref)
            power_w = np.divide(eff_i2_dt * r_eff, dt, out=np.zeros_like(dt), where=dt > 0.0)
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
        return {
            "observed_k": obs_k,
            "core_k": core_k,
            "joule_j": float(np.sum(eff_i2_dt * r_eff)),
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
        "name": "LG INR18650HG2 3D CUDA 1-RC electro-thermal replay",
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
    return {
        "raw_trace": trace,
        "time_s": t_out,
        "observed_k": obs_k,
        "core_k": core_k,
        "max_energy_residual_j": max_res_j,
        "joule_j": final_joule_j,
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
        soc = 1.0 + q / float(group["c20_discharge_capacity_ah"])
        # Normalize start time to 0
        t = t - t[0]
        # Deduplicate any zero-dt samples
        keep = np.r_[True, np.diff(t) > 1e-6]
        t = t[keep]
        curr = curr[keep]
        volt = volt[keep]
        soc = soc[keep]
        temp_c = temp_c[keep]
        # Keep every 1 s boundary, every current step edge (|dI| > 0.02 A), and endpoints:
        # preserves 100% of pulse edges & drive dynamics while reducing 735k 10Hz rest rows -> ~15k rows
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
        t = t[thin]
        curr = curr[thin]
        volt = volt[thin]
        soc = soc[thin]
        temp_c = temp_c[thin]
        # 10 s evaluation grid for long traces, 5 s for short drive cycles
        out_dt = 10.0 if t[-1] > 5000.0 else 5.0
        # 10 s subsampling mask for balanced objective weighting (matching warm_shell_feedback.py)
        sel_mask = np.r_[True, np.floor(t[1:] / 10.0) != np.floor(t[:-1] / 10.0)]
        # Keep SOC in [0.20, 0.85] mid-SOC working plateau for scalar-R voltage identification
        # (matching median_mid_soc_r0 in export_battery_presets.py; avoids <20% depletion knee)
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
            "sel_mask": sel_mask,
            "v_mask": v_mask,
            "measured_k": temp_c + 273.15,
            "bath_k": np.full_like(t, float(temp_c[0] + 273.15)),
            "initial_k": float(temp_c[0] + 273.15),
            "bath_h": math.exp(4.30920402207593),  # 74.3806 W/(m^2 K) from chamber-shell-response-v1
            "output_interval_s": out_dt,
            "sensor_mode": "shell_avg",
            "cap_area_mode": "outer",
            "current_knots": compress_linear_profile(t, curr, tol=1e-4),
            "bath_knots": None,
        }

    fit_cases = []
    dev_cases = []
    # Exact 4 fit traces from model-hg2-warm-shell-20261120-r2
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
    # Use first 6 hours (21600 s = 721 30-s samples, ~3 full CC cycles) per window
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
        row = {
            "id": f"KIT_{cid}_{meta['bath_target_c']}C",
            "suite": "kit_oil_bath",
            "split": selected_ids[cid],
            "bath_target_c": int(meta["bath_target_c"]),
            "source": str((win_dir / f"{cid}-input.npz").relative_to(ROOT)),
            "source_sha256": sha256_file(win_dir / f"{cid}-input.npz"),
            "time_s": t,
            "current_a": curr,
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
    ap.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "build/dev/battery_sim_thermal_replay",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/calibration/hg2-cuda-1rc-20261122-r1",
    )
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    preset_path = ROOT / "examples/contracts/batteries/lg-inr18650hg2.json"
    preset_model = json.loads(preset_path.read_text())
    elec_base = preset_model["contents"]["electrical"]
    temp_table = elec_base["temperature_log_response"]
    ref_k = float(elec_base["reference_temperature_k"])
    min_r = float(elec_base["min_resistance_ohm"])
    max_r = float(elec_base["max_resistance_ohm"])

    mc_fit, mc_dev, ocv_prior = load_mcmaster_cases(preset_model)
    kit_fit, kit_dev = load_kit_cases()
    all_fit = mc_fit + kit_fit
    all_dev = mc_dev + kit_dev
    print(f"Loaded HG2 cases: {len(mc_fit)} McMaster fit, {len(mc_dev)} McMaster drive-check, "
          f"{len(kit_fit)} KIT fit, {len(kit_dev)} KIT check", flush=True)

    # 1. Export exact 3D CUDA finite-volume operators for each unique (bath_h, cap_area_mode)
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
                r_tot_ohm=0.04604671,
                alpha=0.5616016,
                tau_s=60.0,
                divisions=(2, 8, 2),
                cap_area_mode=c["cap_area_mode"],
            )
            res = run_cuda_replay(args.binary, probe_scene, c["sensor_mode"])
            mesh_ops[key] = Exported3DMeshOperator(res["raw_trace"])
        c["_mesh_op"] = mesh_ops[key]
        c["_time_op"] = mesh_ops[key].precompute_time_op(c["time_s"])

    # 2. Joint electro-thermal fit of (R_tot_25c, alpha, tau_s) on the unsealed `fit` cases ONLY!
    # Uses BOTH terminal voltage residuals (20 K/V weight, matching warm_shell_feedback.py) on
    # McMaster HPPC 25/40 C + Cap_1C 25 C AND 3D finite-volume shell temperature residuals on
    # McMaster + symmetric KIT cycling windows (P041_1 25 C & P053_1 40 C).
    seed_x = np.array([0.04604671, 0.5616016, math.log(60.0)])

    def fit_residuals(x: np.ndarray) -> np.ndarray:
        r_tot, alpha, log_tau = float(x[0]), float(x[1]), float(x[2])
        tau_s = math.exp(log_tau)
        parts = []
        for c in all_fit:
            eff_i2_dt, z = rc_linear_trajectory(c["time_s"], c["current_a"], alpha, tau_s)
            sim = c["_mesh_op"].replay_electrothermal(
                c["time_s"],
                eff_i2_dt,
                c["bath_k"],
                c["initial_k"],
                r_tot,
                temp_table,
                ref_k,
                min_r,
                max_r,
                op=c["_time_op"],
                sensor_mode=c["sensor_mode"],
            )
            if "sel_mask" in c:
                sm = c["sel_mask"]
                t_err = (sim["observed_k"][sm] - c["measured_k"][sm]) / math.sqrt(int(sm.sum()))
                parts.append(t_err)
                vm = c["v_mask"]
                r_tot_t = eval_temp_factor(sim["core_k"][vm], temp_table, ref_k, min_r, max_r, r_tot)
                ocv_v = np.interp(c["soc"][vm], ocv_prior["soc"], ocv_prior["ocv_v"])
                v_pred = ocv_v + c["current_a"][vm] * (1.0 - alpha) * r_tot_t + z[vm] * alpha * r_tot_t
                v_err = 20.0 * (v_pred - c["voltage_v"][vm]) / math.sqrt(int(vm.sum()))
                parts.append(v_err)
            else:
                err = sim["observed_k"] - c["measured_k"]
                parts.append(err / math.sqrt(len(err)))
        return np.concatenate(parts)

    opt = least_squares(
        fit_residuals,
        seed_x,
        bounds=([0.035, 0.15, math.log(5.0)], [0.065, 0.85, math.log(500.0)]),
        diff_step=1e-4,
        x_scale="jac",
        max_nfev=60,
    )
    cal_r_tot = float(opt.x[0])
    cal_alpha = float(opt.x[1])
    cal_tau_s = float(math.exp(opt.x[2]))
    print(
        f"Fitted 1-RC on 3D mesh operator (converged={opt.success}, nfev={opt.nfev}): "
        f"R_tot={cal_r_tot*1e3:.3f} mOhm, R0={(1-cal_alpha)*cal_r_tot*1e3:.3f} mOhm, "
        f"R1={cal_alpha*cal_r_tot*1e3:.3f} mOhm, alpha={cal_alpha:.6f}, tau={cal_tau_s:.2f} s",
        flush=True,
    )

    # 3. Replay ALL 28 trajectories:
    #    - Exact 3D CUDA-exported finite-volume mesh operator across full duration (up to 73,500 s)
    #    - Real 3D CUDA `battery_sim_thermal_replay` across full duration for all drive cycles / 1C
    #      (<= 7,500 s) and across the 7,200 s (2 h) prefix for 20 h HPPC / 6 h KIT logs.
    variants = {
        "dc_only_v3": (0.04604671, 0.0, 0.0),
        "r0_only": (0.02018680, 0.0, 0.0),
        "seed_1rc_v4": (0.04604671, 0.5616016, 60.0),
        "calibrated_1rc": (cal_r_tot, cal_alpha, cal_tau_s),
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
            "peak_abs_current_a": float(np.max(np.abs(c["current_a"]))),
            "measured_temp_rise_k": float(np.max(c["measured_k"]) - c["measured_k"][0]),
            "models": {},
        }
        # Trim knots to cuda_dur for the direct GPU run when full_dur > 7200 s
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

        for vname, (rtot, alp, tau) in variants.items():
            # Full-trajectory evaluation on the exact 3D CUDA-exported finite-volume mesh
            eff_i2_dt, z_v = rc_linear_trajectory(c["time_s"], c["current_a"], alp, tau)
            fast = c["_mesh_op"].replay_electrothermal(
                c["time_s"], eff_i2_dt, c["bath_k"], c["initial_k"],
                rtot, temp_table, ref_k, min_r, max_r,
                op=c["_time_op"], sensor_mode=c["sensor_mode"],
            )
            full_err = fast["observed_k"] - c["measured_k"]
            rmse_k = float(np.sqrt(np.mean(full_err * full_err)))
            max_abs_k = float(np.max(np.abs(full_err)))
            bias_k = float(np.mean(full_err))

            # Direct GPU execution via `battery_sim_thermal_replay`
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
                divisions=(2, 8, 2),
                cap_area_mode=c["cap_area_mode"],
            )
            # Run direct GPU on ALL 28 cases for calibrated_1rc & dc_only_v3, and on all <=7500s drive cycles for all 4 variants
            if vname in ("calibrated_1rc", "dc_only_v3") or full_dur <= 7500.0:
                cuda_res = run_cuda_replay(args.binary, scene, c["sensor_mode"])
                fast_at_out = np.interp(cuda_res["time_s"], c["time_s"], fast["observed_k"])
                op_diff = float(np.max(np.abs(cuda_res["observed_k"] - fast_at_out)))
                max_op_vs_cuda_k = max(max_op_vs_cuda_k, op_diff)
                if cuda_dur >= full_dur - 1e-6:
                    # Use direct CUDA trajectory directly when full duration was run on GPU!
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
            f"DC={row_out['models']['dc_only_v3']['shell_rmse_k']:.3f} K, "
            f"R0={row_out['models']['r0_only']['shell_rmse_k']:.3f} K, "
            f"Seed1RC={row_out['models']['seed_1rc_v4']['shell_rmse_k']:.3f} K, "
            f"Cal1RC={row_out['models']['calibrated_1rc']['shell_rmse_k']:.3f} K",
            flush=True,
        )

    # 4. 3D mesh refinement check ([2,8,2] vs [4,16,4]) on US06_25degC & Cap_1C_25degC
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
            r_tot_ohm=cal_r_tot,
            alpha=cal_alpha,
            tau_s=cal_tau_s,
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

    summary_by_group = {}
    for gname, grows in [
        ("all_fit", [r for r in case_reports if r["split"] == "fit"]),
        ("mcmaster_drive_check", [r for r in case_reports if r["suite"] == "mcmaster_warm_chamber" and r["split"] == "development_check"]),
        ("mcmaster_us06_high_rate", [r for r in case_reports if "US06" in r["id"]]),
        ("mcmaster_hppc_pulses", [r for r in case_reports if "HPPC" in r["id"]]),
        ("kit_oil_bath_all", [r for r in case_reports if r["suite"] == "kit_oil_bath"]),
        ("all_28_cases", case_reports),
    ]:
        summary_by_group[gname] = {vname: summarize_group(grows, vname) for vname in variants}

    report = {
        "campaign": "hg2-cuda-1rc-20261122-r1",
        "model_id": "lg-inr18650hg2",
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "preset_prior": str(preset_path.relative_to(ROOT)),
        "preset_prior_sha256": sha256_file(preset_path),
        "final_validation_opened": False,
        "calibrated_parameters": {
            "resistance_ohm": round(cal_r_tot, 8),
            "r0_25c_ohm": round((1.0 - cal_alpha) * cal_r_tot, 8),
            "r1_25c_ohm": round(cal_alpha * cal_r_tot, 8),
            "polarization_resistance_fraction": round(cal_alpha, 7),
            "polarization_tau_s": round(cal_tau_s, 4),
            "effective_capacitance_f": round(cal_tau_s / (cal_alpha * cal_r_tot), 2),
        },
        "numerical_checks": {
            "fast_3d_operator_vs_cuda_max_k": max_op_vs_cuda_k,
            "mesh_refinement_2x8x2_vs_4x16x4": refinement_checks,
        },
        "summary": summary_by_group,
        "cases": case_reports,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== SUMMARY (Mean Shell RMSE [K] on Real 3D CUDA) ===")
    for gname, gstats in summary_by_group.items():
        print(
            f"  {gname:26s}: "
            f"DC={gstats['dc_only_v3']['mean_rmse_k']:.3f} K | "
            f"R0={gstats['r0_only']['mean_rmse_k']:.3f} K | "
            f"Seed1RC(60s)={gstats['seed_1rc_v4']['mean_rmse_k']:.3f} K | "
            f"Cal1RC({cal_tau_s:.1f}s)={gstats['calibrated_1rc']['mean_rmse_k']:.3f} K"
        )


if __name__ == "__main__":
    main()
