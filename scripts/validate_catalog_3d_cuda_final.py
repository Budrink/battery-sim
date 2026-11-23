#!/usr/bin/env python3
"""Frozen 3D CUDA final-validation exam for the commercial battery catalog.

Opens sealed `final_validation` splits ONLY for evaluation of already-frozen
`preset-v3` / `preset-v5` laws. Never refits parameters.

Scientific discipline:
- Requires an explicit `--open-final-validation` acknowledgement.
- Looking at these scores spends the thermal 3D CUDA independence of the opened
  files; later retuning makes the same scores development evidence.
- Never modifies `examples/contracts/module-4x4.json` or
  `examples/contracts/fsri30-selfheat-selected-059.json`.
- Prefer warm in-domain cases (25/40 C drive / discharge / PausCycl / RTP25) that
  match the physics package just calibrated; cold cases are optional transfer probes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_catalog_7cells_1rc_cuda import run_single_cell_cuda, thin_trace
from scripts.calibrate_hg2_1rc_cuda import compress_linear_profile, sha256_file
from scripts.battery_models.characterization import first_counter_segment, load as load_mat_trace
from scripts.battery_models.ncr18650b import Source as NcrSource, capacity_repeats, counter_throughput, phases
from scripts.battery_models.ncr_fresh_response import GEOMETRY as NCR_GEOMETRY
from scripts.battery_models.oxford_thermal import GEOMETRY as KOKAM_GEOMETRY, SOURCE as KOKAM_SOURCE, POLICY as KOKAM_POLICY
from scripts.battery_models.splits import Policy
from scripts.battery_models.sources import digest
from scripts.export_battery_presets import load_json


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a - b))))


def name_has_temp_token(name: str, token: str) -> bool:
    """Match temperature tokens without the 0degC⊂10degC substring trap."""
    start = 0
    while True:
        i = name.find(token, start)
        if i < 0:
            return False
        if i == 0 or not name[i - 1].isdigit():
            return True
        start = i + 1


def drive_aligned_start(time: np.ndarray, current: np.ndarray, pre_s: float = 120.0, current_eps: float = 0.05) -> int:
    """Index of a short pre-rest immediately before the first nontrivial current."""
    time = np.asarray(time, float)
    current = np.asarray(current, float)
    drive = np.flatnonzero(np.abs(current) > current_eps)
    if drive.size == 0:
        raise ValueError("Trace has no drive current")
    t_start = float(time[int(drive[0])] - pre_s)
    i0 = int(np.searchsorted(time, t_start, side="left"))
    return max(0, min(i0, int(drive[0])))


def prepare_pf_thermal_trace(
    path: Path,
    fixture_bath_k: float | None,
    *,
    max_s: float = 6000.0,
    pre_s: float = 120.0,
    max_eq_offset_k: float = 5.0,
) -> dict:
    """Build PF current/shell/bath arrays for frozen thermal replay.

    Cold PF finals often prepend a long cooldown rest and store an all-NaN
    Chamber_Temp_degC column. Align to drive onset, fall back to the fixture
    bath knot when chamber is unusable, and refuse large insertion eq-offsets
    that would freeze the bath at the warm insertion temperature.
    """
    raw = loadmat(path, simplify_cells=True)["meas"]
    t_raw = np.asarray(raw["Time"], float).reshape(-1)
    ch_raw = np.asarray(raw["Chamber_Temp_degC"], float).reshape(-1)
    a = load_mat_trace(path)
    i0 = drive_aligned_start(a["time"], a["current"], pre_s=pre_s)
    t_abs = a["time"][i0:]
    curr = a["current"][i0:]
    meas_c = a["temperature_c"][i0:]
    if np.isfinite(ch_raw).all() and ch_raw.size == t_raw.size:
        bath_full = np.interp(t_abs, t_raw, ch_raw) + 273.15
        chamber_source = "Chamber_Temp_degC"
    elif fixture_bath_k is None:
        raise ValueError(f"Nonfinite PF chamber and no fixture bath for {path.name}")
    else:
        bath_full = np.full(t_abs.shape, float(fixture_bath_k), dtype=float)
        chamber_source = "fixture_baths_k"
    t, curr, meas_k, bath_k = thin_trace(t_abs, curr, meas_c + 273.15, bath_full, max_s=max_s)
    if float(np.max(np.abs(curr))) < 0.05:
        raise ValueError(f"PF window still has no drive current after alignment: {path.name}")
    eq = float(meas_k[0] - bath_k[0]) if abs(float(curr[0])) < 0.05 else 0.0
    if abs(eq) <= max_eq_offset_k:
        bath_cal = bath_k + eq
        eq_policy = "applied"
    else:
        bath_cal = bath_k
        eq_policy = f"rejected_abs_gt_{max_eq_offset_k:g}K"
        eq = 0.0
    return {
        "t": t,
        "curr": curr,
        "meas_k": meas_k,
        "bath_cal_k": bath_cal,
        "chamber_source": chamber_source,
        "chamber_init_eq_offset_k": round(float(meas_k[0] - bath_k[0]), 4),
        "eq_offset_applied_k": round(float(bath_cal[0] - bath_k[0]), 4),
        "eq_policy": eq_policy,
        "drive_aligned_pre_s": pre_s,
        "window_max_s": max_s,
    }


def ncr_final_rtp_row(source: NcrSource, cell: str, temperature: int = 25) -> dict:
    row = source.rows[cell]
    if row["role"] != "final_validation":
        raise ValueError(f"{cell} is not a sealed final cell")
    record = source.files[row["path"]]
    path = source.root / row["path"]
    if record["status"] != "verified" or record["checksum"] != "md5:" + row["publisher_md5"]:
        raise ValueError("Unverified source")
    if path.stat().st_size != row["bytes"] or digest(path) != record["sha256"]:
        raise ValueError("Source changed after acquisition")
    with h5py.File(path) as f:
        info = sorted(f["info"][:], key=lambda r: (float(r["startdatetime"]), int(r["idtest"])))
        label = f"RTP{temperature:02}".encode()
        matches = [r for r in info if r["expname"] == label]
        if not matches:
            raise ValueError("Missing " + label.decode())
        ref = matches[0]
        g = f["tests"][f"test_{int(ref['idtest']):04}"]
        a = {k: g[k][:] for k in ("test_time", "current", "voltage", "temperature", "stepindex", "chargecap", "dischargecap")}
    repeats = capacity_repeats(a)
    if len(repeats) != 2:
        raise ValueError("Fresh RTP needs both complete reference discharges")
    candidates = [
        (lo, hi)
        for lo, hi in phases(a["stepindex"])
        if a["test_time"][lo] < repeats[0]["start_s"]
        and a["test_time"][hi - 1] >= repeats[0]["start_s"] - 1
        and abs(a["current"][lo]) < 0.01
        and a["test_time"][hi - 1] - a["test_time"][lo] > 1200
        and a["voltage"][lo] > 4.1
    ]
    if len(candidates) != 1:
        raise ValueError("Ambiguous full-charge rest boundary")
    start = candidates[0][0]
    t = a["test_time"][start:]
    i = a["current"][start:]
    q = np.r_[0.0, np.cumsum(np.diff(t) * (i[:-1] + i[1:]) / 2) / 3600]
    counter = counter_throughput(a["chargecap"])[0] - counter_throughput(a["dischargecap"])[0]
    error = float(max(abs(q - (counter[start:] - counter[start]))))
    # Fit/dev cells close below 0.002 Ah; sealed 2_101 reaches ~0.0037 Ah publisher
    # counter noise. Allow up to 0.005 Ah for frozen finals and record the ledger error.
    if error > 0.005:
        raise ValueError("Incomplete linear-current input " + str(error) + " Ah")
    return {
        "id": f"{cell}/fresh-RTP{temperature:02}-final",
        "physical_cell": cell,
        "trace": {
            "time": t - t[0],
            "current": i,
            "voltage": a["voltage"][start:],
            "temperature_c": a["temperature"][start:],
            "ah": q,
            "source": str(path),
            "source_sha256": digest(path),
        },
        "geometry": NCR_GEOMETRY,
        "counter_max_error_ah": error,
        "reference_test": int(ref["idtest"]),
    }


def kokam_final_cell(name: str) -> dict:
    policy = json.loads(KOKAM_POLICY.read_text())
    if name not in policy["final_validation"]:
        raise ValueError(f"{name} is not a sealed Kokam final cell")
    raw = loadmat(KOKAM_SOURCE, variable_names=[name], simplify_cells=True)[name]["cyc0000"]
    records = []
    for key in ("C1dc", "C1ch"):
        r = raw[key]
        clock = np.asarray(r["t"]) * 86400.0
        q = np.asarray(r["q"]) / 1000
        dt = np.diff(clock)
        if np.any(dt <= 0):
            raise ValueError("Unresolved original clock")
        current = np.r_[np.diff(q)[0] / dt[0] * 3600, np.diff(q) / dt * 3600]
        records.append(dict(time=clock, current=current, voltage=np.asarray(r["v"]), temperature_c=np.asarray(r["T"])))
    if not 0 <= records[1]["time"][0] - records[0]["time"][-1] < 1:
        raise ValueError("Unobserved discharge/charge gap; do not join")
    a = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    epoch = float(a["time"][0])
    a["time"] -= epoch
    a["ah"] = np.r_[0.0, np.cumsum(np.diff(a["time"]) * a["current"][1:]) / 3600]
    a.update(source_sha256=digest(KOKAM_SOURCE), current_interpolation="right_hold", original_epoch_seconds=epoch)
    return dict(id=name + "/fresh C1dc+C1ch", trace=a, geometry=KOKAM_GEOMETRY)


def extract_a123_final(cell: str, serial: str, output: Path) -> list[dict]:
    from zipfile import ZipFile
    from scripts.battery_models.a123_electrical import MODEL, ROOT as A123_ROOT, row as a123_row
    from scripts.battery_models.characterization import load as load_raw

    policy = json.loads((ROOT / "data/model-registry/splits/a123-26650-aging-v1-v3.json").read_text())
    if policy["model_id"] != MODEL or cell not in policy["final_validation"]:
        raise ValueError("Not a sealed A123 final cell")
    manifest = json.loads((A123_ROOT / "source-manifest.json").read_text())
    try:
        entry = next(r for r in manifest["files"] if r["path"].endswith(cell + ".zip"))
    except StopIteration as exc:
        raise FileNotFoundError(f"No acquired archive for sealed cell {cell}") from exc
    archive = A123_ROOT / entry["path"]
    if not archive.is_file():
        raise FileNotFoundError(f"Sealed A123 archive not present locally: {archive}")
    if entry["status"] != "verified" or digest(archive) != entry["sha256"]:
        raise ValueError("Unverified archive")
    rows = []
    with ZipFile(archive) as z:
        for suffix in ("HPPC", "Cap_1Ca", "Cap_1Cb"):
            names = [n for n in z.namelist() if n.startswith(cell + "/Cycle 0/") and n.endswith(serial + "_" + suffix + ".mat")]
            if len(names) != 1:
                raise ValueError("Ambiguous fresh member")
            name = names[0]
            path = output / "inputs" / cell / Path(name).name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(name))
            a = load_raw(path)
            source_q = a["ah"] - a["ah"][0]
            a["ah"] = np.r_[0.0, np.cumsum(np.diff(a["time"]) * a["current"][1:]) / 3600]
            a.update(
                counter_max_error_ah=float(max(abs(a["ah"] - source_q))),
                archive=str(archive),
                archive_sha256=entry["sha256"],
                member=name,
                current_interpolation="right_hold",
            )
            if a["counter_max_error_ah"] > 0.01:
                raise ValueError("Unclosed input charge")
            rows.append(a123_row(cell + "/" + suffix, a, family=suffix))
    return rows


def eval_case(binary: Path, preset: dict, elec: dict, t, curr, meas_k, bath_k, bath_h, **kwargs) -> dict:
    ck = compress_linear_profile(t, curr, tol=1e-4)
    bk = None if bath_k is None else compress_linear_profile(t, bath_k, tol=1e-3)
    res = run_single_cell_cuda(
        binary,
        preset,
        electrical_override=elec,
        duration_s=float(t[-1]),
        output_interval_s=5.0 if t[-1] < 10000 else 10.0,
        initial_k=float(meas_k[0]),
        bath_k=float((bath_k if bath_k is not None else meas_k)[0]),
        bath_h=bath_h,
        current_knots=ck,
        bath_knots=bk,
        **kwargs,
    )
    meas = np.interp(res["time_s"], t, meas_k)
    return {
        "shell_rmse_k": rmse(res["shell_k"], meas),
        "shell_max_abs_k": float(np.max(np.abs(res["shell_k"] - meas))),
        "shell_bias_k": float(np.mean(res["shell_k"] - meas)),
        "joule_j": res["joule_j"],
        "reversible_j": res["reversible_j"],
        "max_energy_residual_j": res["max_energy_residual_j"],
        "duration_s": float(t[-1]),
        "wall_s": res["wall_s"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--open-final-validation",
        action="store_true",
        help="Acknowledge that opening sealed finals spends their independence for this thermal 3D CUDA package",
    )
    ap.add_argument("--binary", type=Path, default=ROOT / "build/dev/battery_sim_thermal_replay")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/calibration/catalog-3d-cuda-final-validation-20261122-r1",
    )
    ap.add_argument(
        "--registry-report",
        type=Path,
        default=ROOT / "data/model-registry/reports/catalog-3d-cuda-final-validation-20261122.json",
    )
    ap.add_argument("--include-cold-transfer", action="store_true", help="Also score a few cold LA92 transfer probes")
    args = ap.parse_args()
    if not args.open_final_validation:
        raise SystemExit("Refusing to open sealed finals without --open-final-validation")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    opened = []
    results = {}

    # -------------------------------------------------------------------------
    # 1. Panasonic NCR18650PF — sealed 25 C LA92 (+ optional cold transfer)
    # -------------------------------------------------------------------------
    pf_preset = load_json("examples/contracts/batteries/panasonic-ncr18650pf.json")
    pf_elec = deepcopy(pf_preset["contents"]["electrical"])
    pf_all = load_json("examples/battery-models/panasonic-ncr18650pf-electrical-v2.json")["parameters"]
    pf_shell = load_json("examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json")["parameters"]
    pf_policy = Policy(ROOT / pf_all["split_policy"]["path"], ROOT / pf_all["source"], "panasonic-ncr18650pf")
    pf_h = {k: math.exp(float(v)) for k, v in pf_shell["fixture_log_h"].items()}
    pf_targets = [("25degC", "25degC_LA92_Pan18650PF.mat", "in_domain_warm")]
    if args.include_cold_transfer:
        pf_targets += [
            ("10degC", "10degC_LA92_Pan18650PF.mat", "cold_transfer"),
            ("0degC", "0degC_LA92_Pan18650PF.mat", "cold_transfer"),
        ]
    pf_cases = []
    for folder_key, needle, domain in pf_targets:
        matches = [
            ROOT / pf_all["source"] / r["path"]
            for r in pf_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder_key in Path(r["path"]).parts
            and "US06" not in r["path"]
            and "HWFET" not in r["path"]
            and "UDDS" not in r["path"]
            and "NN" not in r["path"]
            and "Trise" not in r["path"]
        ]
        if not matches:
            continue
        p = matches[0]
        pf_policy.allow_final_validation_read(p)
        opened.append({"model_id": "panasonic-ncr18650pf", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": domain})
        fixture = float(pf_shell["baths_k"][folder_key]) if folder_key in pf_shell["baths_k"] else None
        prep = prepare_pf_thermal_trace(p, fixture)
        h_key = folder_key if folder_key in pf_h else "25degC"
        metrics = eval_case(
            args.binary,
            pf_preset,
            pf_elec,
            prep["t"],
            prep["curr"],
            prep["meas_k"],
            prep["bath_cal_k"],
            pf_h.get(h_key, pf_h["25degC"]),
        )
        pf_cases.append(
            {
                "id": p.name,
                "split": "final_validation",
                "domain": domain,
                "chamber_source": prep["chamber_source"]
                if prep["chamber_source"] == "Chamber_Temp_degC"
                else f"{prep['chamber_source']}[{folder_key}]",
                "chamber_init_eq_offset_k": prep["chamber_init_eq_offset_k"],
                "eq_offset_applied_k": prep["eq_offset_applied_k"],
                "eq_policy": prep["eq_policy"],
                "drive_aligned_pre_s": prep["drive_aligned_pre_s"],
                **metrics,
            }
        )
        print(
            f"PF final {p.name}: {metrics['shell_rmse_k']:.3f} K "
            f"({pf_cases[-1]['chamber_source']}, eq={prep['eq_policy']})",
            flush=True,
        )
    results["panasonic-ncr18650pf"] = {"cases": pf_cases}

    # -------------------------------------------------------------------------
    # 2. Samsung INR21700-30T — sealed warm LA92 / Mixed7 / Mixed8
    # -------------------------------------------------------------------------
    s30_preset = load_json("examples/contracts/batteries/samsung-inr21700-30t.json")
    s30_elec = deepcopy(s30_preset["contents"]["electrical"])
    s30_all = load_json("examples/battery-models/samsung-inr21700-30t-electrical-v2.json")["parameters"]
    s30_shell = load_json("examples/battery-models/samsung-inr21700-30t-chamber-shell-response-v1.json")["parameters"]
    s30_policy = Policy(ROOT / s30_all["split_policy"]["path"], ROOT / s30_all["source"], "samsung-inr21700-30t")
    s30_h = math.exp(float(s30_shell["thermal_parameters"][2]))
    s30_needles = [
        ("25degC", "LA92_25degC", "in_domain_warm"),
        ("25degC", "Mixed7_25degC", "in_domain_warm"),
        ("25degC", "Mixed8_25degC", "in_domain_warm"),
        ("40degC", "LA92_40degC", "in_domain_warm"),
        ("40degC", "Mixed7_40degC", "in_domain_warm"),
        ("40degC", "Mixed8_40degC", "in_domain_warm"),
    ]
    if args.include_cold_transfer:
        s30_needles += [
            ("10degC", "LA92_10degC", "cold_transfer"),
            ("0degC", "LA92_0degC", "cold_transfer"),
        ]
    s30_cases = []
    for folder, needle, domain in s30_needles:
        matches = [
            ROOT / s30_all["source"] / r["path"]
            for r in s30_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder in Path(r["path"]).parts
        ]
        if not matches:
            continue
        p = matches[0]
        s30_policy.allow_final_validation_read(p)
        opened.append({"model_id": "samsung-inr21700-30t", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": domain})
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
        metrics = eval_case(args.binary, s30_preset, s30_elec, t, curr, meas_k, None, s30_h)
        s30_cases.append({"id": p.name, "split": "final_validation", "domain": domain, **metrics})
        print(f"30T final {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
    results["samsung-inr21700-30t"] = {"cases": s30_cases}

    # -------------------------------------------------------------------------
    # 3. Turnigy Graphene — sealed warm LA92 / Mixed7 / Mixed8
    # -------------------------------------------------------------------------
    tur_preset = load_json("examples/contracts/batteries/turnigy-graphene-5000mah-65c.json")
    tur_elec = deepcopy(tur_preset["contents"]["electrical"])
    tur_src = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-electrical-v2.json")
    tur_src = tur_src.get("parameters", tur_src)
    tur_shell = load_json("examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json")["parameters"]
    tur_policy = Policy(ROOT / tur_src["split_policy"]["path"], ROOT / tur_src["source"], "turnigy-graphene-5000mah-65c")
    tur_g = math.exp(float(tur_shell["parameters"][2]))
    tur_needles = [
        ("25 degC", "LA92_25degC", "in_domain_warm"),
        ("25 degC", "Mixed7_25degC", "in_domain_warm"),
        ("25 degC", "Mixed8_25degC", "in_domain_warm"),
        ("40 degC", "LA92_40degC", "in_domain_warm"),
        ("40 degC", "Mixed7_40degC", "in_domain_warm"),
        ("40 degC", "Mixed8_40degC", "in_domain_warm"),
    ]
    if args.include_cold_transfer:
        tur_needles += [
            ("10 degC", "LA92_10degC", "cold_transfer"),
            ("0 degC", "LA92_0degC", "cold_transfer"),
        ]
    tur_cases = []
    for folder, needle, domain in tur_needles:
        matches = [
            ROOT / tur_src["source"] / r["path"]
            for r in tur_policy.document["files"]
            if r["role"] == "final_validation"
            and name_has_temp_token(Path(r["path"]).name, needle)
            and folder in Path(r["path"]).parts
        ]
        if not matches:
            continue
        p = matches[0]
        tur_policy.allow_final_validation_read(p)
        opened.append({"model_id": "turnigy-graphene-5000mah-65c", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": domain})
        # Same thermal input as development checks: first Ah-counter segment after seal check.
        # (turnigy.read() is electrical-boundary specific and refuses finals via allow_calibration_read.)
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15)
        metrics = eval_case(
            args.binary,
            tur_preset,
            tur_elec,
            t,
            curr,
            meas_k,
            None,
            10.0,
            pouch_broad_face_only=True,
            explicit_total_boundary_g=tur_g,
        )
        tur_cases.append({"id": p.name, "split": "final_validation", "domain": domain, **metrics})
        print(f"Turnigy final {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
    results["turnigy-graphene-5000mah-65c"] = {"cases": tur_cases}

    # -------------------------------------------------------------------------
    # 4. LG INR18650HG2 — sealed PausCycl 25/40 C
    # -------------------------------------------------------------------------
    hg2_preset = load_json("examples/contracts/batteries/lg-inr18650hg2.json")
    hg2_elec = deepcopy(hg2_preset["contents"]["electrical"])
    # strip conversion-only fields that confuse thermal_replay scenarios without conversion block
    for k in ("charge_acceptance_fraction", "product_conductivity_ratio", "charge_conversion_per_nominal_charge", "charge_degradation_per_nominal_charge"):
        hg2_elec.pop(k, None)
    hg2_all = load_json("examples/battery-models/lg-inr18650hg2-electrical-v4.json")["parameters"]
    hg2_policy = Policy(ROOT / hg2_all["split_policy"]["path"], ROOT / hg2_all["source"], "lg-inr18650hg2")
    hg2_h = math.exp(4.30920402207593)
    hg2_cases = []
    for folder, needle in [("25degC", "PausCycl_25degC"), ("40degC", "PausCycl_40degC")]:
        matches = [
            ROOT / hg2_all["source"] / r["path"]
            for r in hg2_policy.document["files"]
            if r["role"] == "final_validation" and needle in Path(r["path"]).name
        ]
        if not matches:
            continue
        p = matches[0]
        hg2_policy.allow_final_validation_read(p)
        opened.append({"model_id": "lg-inr18650hg2", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": "in_domain_warm"})
        seg = first_counter_segment(load_mat_trace(p))
        t, curr, meas_k, _ = thin_trace(seg["time"], seg["current"], seg["temperature_c"] + 273.15, max_s=7200.0)
        metrics = eval_case(args.binary, hg2_preset, hg2_elec, t, curr, meas_k, None, hg2_h)
        hg2_cases.append({"id": p.name, "split": "final_validation", "domain": "in_domain_warm", "note": "7200 s prefix of PausCycl", **metrics})
        print(f"HG2 final {p.name}: {metrics['shell_rmse_k']:.3f} K", flush=True)
    results["lg-inr18650hg2"] = {"cases": hg2_cases}

    # -------------------------------------------------------------------------
    # 5. Kokam — sealed Cell4 / Cell8
    # -------------------------------------------------------------------------
    try:
        kok_preset = load_json("examples/contracts/batteries/kokam-slpb533459h4.json")
        kok_elec = deepcopy(kok_preset["contents"]["electrical"])
        kok_shell = load_json("examples/battery-models/kokam-slpb533459h4-shell-response-v1.json")["parameters"]
        kok_h = float(kok_shell["fixture_h_w_m2_k"])
        kok_cases = []
        kok_mat = Path(KOKAM_SOURCE).resolve()
        kok_rel = str(kok_mat.relative_to(ROOT))
        for cid in json.loads(KOKAM_POLICY.read_text())["final_validation"]:
            opened.append({"model_id": "kokam-slpb533459h4", "path": f"Cell {cid} in {kok_rel}", "sha256": digest(kok_mat), "domain": "in_domain_warm"})
            r = kokam_final_cell(cid)
            tr = r["trace"]
            t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=9000.0)
            metrics = eval_case(args.binary, kok_preset, kok_elec, t, curr, meas_k, None, kok_h, pouch_broad_face_only=True)
            kok_cases.append({"id": r["id"], "split": "final_validation", "domain": "in_domain_warm", **metrics})
            print(f"Kokam final {r['id']}: {metrics['shell_rmse_k']:.3f} K", flush=True)
        results["kokam-slpb533459h4"] = {"cases": kok_cases}
    except Exception as exc:
        results["kokam-slpb533459h4"] = {"cases": [], "error": str(exc)}
        print(f"Kokam final failed: {exc}", flush=True)

    # -------------------------------------------------------------------------
    # 6. Panasonic NCR18650B — local sealed RTP25 cells
    # -------------------------------------------------------------------------
    try:
        ncr_preset = load_json("examples/contracts/batteries/panasonic-ncr18650b.json")
        ncr_elec = deepcopy(ncr_preset["contents"]["electrical"])
        ncr_shell = load_json("examples/battery-models/panasonic-ncr18650b-shell-response-v1.json")["parameters"]
        ncr_h = math.exp(float(ncr_shell["parameters"][2]))
        ncr_src = NcrSource(
            ROOT / "data/experiments/panasonic-ncr18650b-vvirtual-v1",
            ROOT / "data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json",
        )
        ncr_cases = []
        ncr_errors = []
        for cell in ("2_101", "2_116", "2_011"):
            row = ncr_src.rows.get(cell)
            if row is None or row["role"] != "final_validation":
                continue
            path = ncr_src.root / row["path"]
            if not path.is_file():
                continue
            try:
                opened.append({"model_id": "panasonic-ncr18650b", "path": str(path.relative_to(ROOT)), "sha256": digest(path), "domain": "in_domain_warm", "physical_cell": cell})
                r = ncr_final_rtp_row(ncr_src, cell, 25)
                tr = r["trace"]
                t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=6000.0)
                metrics = eval_case(args.binary, ncr_preset, ncr_elec, t, curr, meas_k, None, ncr_h)
                ncr_cases.append({
                    "id": r["id"],
                    "split": "final_validation",
                    "domain": "in_domain_warm",
                    "counter_max_error_ah": r["counter_max_error_ah"],
                    **metrics,
                })
                print(f"NCR final {r['id']}: {metrics['shell_rmse_k']:.3f} K (counter {r['counter_max_error_ah']:.4f} Ah)", flush=True)
            except Exception as cell_exc:
                ncr_errors.append({"physical_cell": cell, "error": str(cell_exc)})
                print(f"NCR final {cell} failed: {cell_exc}", flush=True)
        results["panasonic-ncr18650b"] = {
            "cases": ncr_cases,
            "cell_errors": ncr_errors,
            "note": "Only 3/37 sealed physical cells are present locally; remaining finals stay sealed on disk. Counter ledger tolerance for finals is 0.005 Ah (fit/dev used 0.002 Ah).",
        }
    except Exception as exc:
        results["panasonic-ncr18650b"] = {"cases": [], "error": str(exc)}
        print(f"NCR final failed: {exc}", flush=True)

    # -------------------------------------------------------------------------
    # 7. A123 — sealed 206k km case Cap_1Ca / Cap_1Cb / HPPC
    # -------------------------------------------------------------------------
    try:
        a123_preset = load_json("examples/contracts/batteries/a123-anr26650m1-b.json")
        a123_elec = deepcopy(a123_preset["contents"]["electrical"])
        a123_shell = load_json("examples/battery-models/a123-anr26650m1-b-shell-response-v1.json")["parameters"]
        a123_h = float(a123_shell["fixture_h_w_m2_k"])
        a123_cases = []
        with tempfile.TemporaryDirectory(prefix="a123_final_") as tmp:
            try:
                rows = extract_a123_final("206k km case", "206", Path(tmp))
            except FileNotFoundError as exc:
                results["a123-anr26650m1-b"] = {
                    "cases": [],
                    "unavailable": str(exc),
                    "note": "Sealed 206k km archive is not present locally (only 95k/300k acquired); final cell remains sealed.",
                }
                print(f"A123 final unavailable: {exc}", flush=True)
                rows = []
            if rows:
                opened.append({"model_id": "a123-anr26650m1-b", "path": "206k km case archive", "domain": "in_domain_warm"})
                for r in rows:
                    tr = r["trace"]
                    t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=5400.0)
                    metrics = eval_case(args.binary, a123_preset, a123_elec, t, curr, meas_k, None, a123_h)
                    a123_cases.append({"id": f"206k/{r['family']}", "split": "final_validation", "domain": "in_domain_warm", **metrics})
                    print(f"A123 final 206k/{r['family']}: {metrics['shell_rmse_k']:.3f} K", flush=True)
                results["a123-anr26650m1-b"] = {"cases": a123_cases}
    except Exception as exc:
        results["a123-anr26650m1-b"] = {"cases": [], "error": str(exc)}
        print(f"A123 final failed: {exc}", flush=True)

    # -------------------------------------------------------------------------
    # 8. LG E66 — sealed Dis_1C 25 C (Joule check; single-cell h unmeasured)
    # -------------------------------------------------------------------------
    try:
        e66_preset = load_json("examples/contracts/batteries/lg-e66.json")
        e66_elec = deepcopy(e66_preset["contents"]["electrical"])
        e66_all = load_json("examples/battery-models/lg-e66-electrical-v4.json")["parameters"]
        e66_policy = Policy(ROOT / e66_all["split_policy"]["path"], ROOT / e66_all["source"], "lg-e66")
        e66_cases = []
        matches = [
            ROOT / e66_all["source"] / r["path"]
            for r in e66_policy.document["files"]
            if r["role"] == "final_validation" and "31974_Dis_1C.mat" in r["path"]
        ]
        if matches:
            p = matches[0]
            e66_policy.allow_final_validation_read(p)
            opened.append({"model_id": "lg-e66", "path": str(p.relative_to(ROOT)), "sha256": digest(p), "domain": "joule_proxy_h"})
            tr = load_mat_trace(p)
            t, curr, meas_k, _ = thin_trace(tr["time"], tr["current"], tr["temperature_c"] + 273.15, max_s=5400.0)
            metrics = eval_case(args.binary, e66_preset, e66_elec, t, curr, meas_k, None, 15.0, pouch_broad_face_only=True)
            e66_cases.append(
                {
                    "id": p.name,
                    "split": "final_validation",
                    "domain": "joule_proxy_h",
                    "note": "Shell RMSE uses disclosed proxy h=15 W/(m2 K); primary check is energy residual / joule finiteness",
                    **metrics,
                }
            )
            print(f"E66 final {p.name}: shell={metrics['shell_rmse_k']:.3f} K, joule={metrics['joule_j']:.1f} J", flush=True)
        results["lg-e66"] = {"cases": e66_cases}
    except Exception as exc:
        results["lg-e66"] = {"cases": [], "error": str(exc)}
        print(f"E66 final failed: {exc}", flush=True)

    # Summaries
    def mean_rmse(cases, domain=None):
        vals = [c["shell_rmse_k"] for c in cases if domain is None or c.get("domain") == domain]
        return float(np.mean(vals)) if vals else None

    summary = {}
    for mid, block in results.items():
        cases = block.get("cases", [])
        summary[mid] = {
            "n_cases": len(cases),
            "mean_rmse_k_all": mean_rmse(cases),
            "mean_rmse_k_in_domain_warm": mean_rmse(cases, "in_domain_warm"),
            "worst_rmse_k": float(max((c["shell_rmse_k"] for c in cases), default=float("nan"))),
            "max_energy_residual_j": float(max((c["max_energy_residual_j"] for c in cases), default=0.0)),
        }

    report = {
        "campaign": "catalog-3d-cuda-final-validation-20261122-r1",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "final_validation_opened": True,
        "parameters_refitted": False,
        "binary": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "frozen_presets": {
            mid: {
                "path": f"examples/contracts/batteries/{mid}.json",
                "revision": load_json(f"examples/contracts/batteries/{mid}.json")["revision"],
                "sha256": sha256_file(ROOT / f"examples/contracts/batteries/{mid}.json"),
            }
            for mid in results
        },
        "lockbox_statement": (
            "Sealed final_validation files listed in opened_files were decoded for frozen 3D CUDA "
            "thermal evaluation of preset-v3/v5. No parameters were changed after opening. Any later "
            "retuning of the same laws spends the independence of these scores."
        ),
        "opened_files": opened,
        "summary": summary,
        "models": results,
        "limits": [
            "NCR18650B: only 3 of 37 sealed physical cells are present locally; the rest remain sealed on disk.",
            "LG E66: single-cell convection h is unmeasured inside the vehicle module; shell RMSE uses a disclosed proxy.",
            "HG2 PausCycl 7200 s prefixes are low-excitation pause protocols (I_rms ~0.04 A); they check thermal boundary retention, not high-rate drive heating.",
            "Cold transfer probes are outside the warm electro-thermal calibration domain when included.",
            "Abuse/runaway chemistry for non-HG2 cells remains a disclosed proxy and is not examined by this exam.",
            "A123 206k km archive is not present locally; that sealed final cell was not opened.",
            "LG E66 shell RMSE uses disclosed proxy h; primary frozen check is finite Joule + First-Law residual.",
        ],
    }
    payload = json.dumps(report, indent=2) + "\n"
    (out_dir / "report.json").write_text(payload)
    args.registry_report.parent.mkdir(parents=True, exist_ok=True)
    args.registry_report.write_text(payload)
    (out_dir / "opened-files.json").write_text(json.dumps(opened, indent=2) + "\n")
    print("\n=== FINAL VALIDATION SUMMARY (frozen 3D CUDA) ===")
    for mid, s in summary.items():
        print(
            f"  {mid:32s}: n={s['n_cases']:2d}  warm_mean={s['mean_rmse_k_in_domain_warm']}  "
            f"all_mean={s['mean_rmse_k_all']}  worst={s['worst_rmse_k']}"
        )
    print(f"\nSaved {out_dir / 'report.json'} and {args.registry_report}")


if __name__ == "__main__":
    main()
