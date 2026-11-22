#!/usr/bin/env python3
"""Export retained cell models into ready-to-use `battery-sim.battery` v1 presets.

Writes `examples/contracts/batteries/*.json` and `examples/contracts/batteries/catalog.json`
from the audited calibration artifacts in `examples/battery-models/` and `examples/contracts/`.

Scientific provenance discipline:
- Never modifies `examples/contracts/module-4x4.json`.
- Keeps `provenance.status = "mixed"` (or `"synthetic"` where applicable) and explicitly
  separates cell-identified electrical/shell/thermal parameters from disclosed proxy
  assumptions (unmeasured single-cell abuse R1/R2/volatile kinetics or unknown single-cell
  pouch envelope dimensions).
- Preserves exact volatile pseudo-species constants (cp=1800, rho=1200, latent=5e5,
  Tb=400, Psat=101325, R=287, Qchem=3.5e6) so presets compose cleanly with the native
  split-LTE gas network without silent rewrites.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "examples/contracts/batteries"


def sha256(rel_path: str) -> str:
    h = hashlib.sha256()
    with (ROOT / rel_path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text())


def median_mid_soc_r0(soc, r0) -> float:
    mid = [float(r) for s, r in zip(soc, r0) if 0.2 <= float(s) <= 0.8]
    mid.sort()
    return mid[len(mid) // 2]


def open_circuit_mid_v(soc, ocv) -> float:
    for i in range(len(soc) - 1):
        if float(soc[i]) <= 0.5 <= float(soc[i + 1]):
            span = float(soc[i + 1]) - float(soc[i])
            w = 0.0 if span <= 0 else (0.5 - float(soc[i])) / span
            return float(ocv[i]) * (1.0 - w) + float(ocv[i + 1]) * w
    return float(ocv[len(ocv) // 2])


def common_volatile(liquid_mass_kg: float) -> dict:
    return {
        "initial_mass_kg": liquid_mass_kg,
        "liquid_cp": 1800.0,
        "density_kg_m3": 1200.0,
        "latent_j_per_kg": 500000.0,
        "boiling_temperature_k": 400.0,
        "saturation_reference_pa": 101325.0,
        "vapor_specific_r": 287.0,
        "relaxation_per_s": 10.0,
        "chemical_j_per_kg": 3500000.0,
    }


def proxy_abuse_conversion(
    fsri_preset: dict,
    contents_volume_m3: float,
    total_contents_c_j_k: float,
    full_charge_energy_j: float,
    net_heat_scale: float = 1.0,
) -> dict:
    """Scale extensive R1/R2/volatile inventories while guaranteeing positive inert heat capacity
    and generous pore headroom (`V_reactant + V_liquid <= 0.62 * V_contents`)."""
    ref_vol = float(fsri_preset["reference_volume_m3"])
    vol_scale = contents_volume_m3 / ref_vol
    conv = copy.deepcopy(fsri_preset["conversion"])
    mass_kg = float(conv["mass_kg"]) * vol_scale
    liq_kg = float(conv["volatile_phase"]["initial_mass_kg"]) * vol_scale
    reactant_cp = 900.0
    liquid_cp = 1800.0
    # Bound reactive + liquid heat capacity to <= 72% of total contents heat capacity,
    # and solid + liquid occupied volume to <= 62% of geometric contents volume.
    thermal_cap_budget = 0.72 * total_contents_c_j_k
    current_cap = mass_kg * reactant_cp + liq_kg * liquid_cp
    if current_cap > thermal_cap_budget:
        factor = thermal_cap_budget / current_cap
        mass_kg *= factor
        liq_kg *= factor
    occupied = mass_kg / 2300.0 + liq_kg / 1200.0
    if occupied > 0.62 * contents_volume_m3:
        factor = (0.62 * contents_volume_m3) / occupied
        mass_kg *= factor
        liq_kg *= factor

    conv["mass_kg"] = mass_kg
    conv["reactant_cp"] = reactant_cp
    conv["activated_cp"] = reactant_cp
    conv["residue_cp"] = min(800.0, reactant_cp)
    conv["net_heat_j_per_kg"] = float(conv["net_heat_j_per_kg"]) * net_heat_scale
    conv["full_charge_energy_j"] = full_charge_energy_j
    conv["volatile_phase"] = common_volatile(liq_kg)
    return conv


def top_vent_law(fsri_preset: dict, area_m2: float, opening_pressure_pa: float, valve_radius_m: float) -> list:
    vent = copy.deepcopy(fsri_preset["vent"])
    vent["area_m2"] = area_m2
    vent["opening_pressure_pa"] = opening_pressure_pa
    vent["damage_opening"]["whole_plate"] = True
    if valve_radius_m > 0.0:
        vent["damage_opening"]["valve"] = {
            "center_m": [0.0, 0.0],
            "radius_m": valve_radius_m,
            "pressure_factor": 0.4,
        }
    return [{"id": "top", "port_suffix": "case:+z:outer", "channel": vent}]


def steel_cylinder_shell(fsri_preset: dict, wall_m: float, rho: float, cp: float, k: float, contact_h: float) -> dict:
    shell = copy.deepcopy(fsri_preset["shell"])
    shell.update(
        material_id="steel-can-prior",
        thickness_m=wall_m,
        density_kg_m3=rho,
        specific_heat_j_kg_k=cp,
        conductivity_w_per_m_k=[k, k, k],
        contents_contact_h=contact_h,
        seam_contact_h=1000.0,
        damage_onset_k=900.0,
    )
    shell["face_materials"] = {
        "+z": {
            "material_id": "cylinder-top-cap-proxy",
            "conductivity_w_per_m_k": [k, k, k],
            "damage_onset_k": 450.0,
            "damage_rate_per_s": 0.001,
            "damage_scale_k": 40.0,
        },
        "-z": {
            "material_id": "cylinder-bottom-can-proxy",
            "conductivity_w_per_m_k": [k, k, k],
            "damage_onset_k": 900.0,
            "damage_rate_per_s": 0.0,
            "damage_scale_k": 40.0,
        },
    }
    return shell


def pouch_laminate_shell(fsri_preset: dict, wall_m: float, rho: float, cp: float, k: float, contact_h: float) -> dict:
    shell = copy.deepcopy(fsri_preset["shell"])
    shell.pop("contents_connectivity_per_m2", None)
    shell.update(
        material_id="aluminum-polymer-pouch-prior",
        thickness_m=wall_m,
        density_kg_m3=rho,
        specific_heat_j_kg_k=cp,
        conductivity_w_per_m_k=[k, k, k],
        contents_contact_h=contact_h,
        seam_contact_h=200.0,
        damage_onset_k=430.0,
        damage_rate_per_s=0.002,
        damage_scale_k=35.0,
        destroyed_conductance_factor=0.1,
    )
    shell["face_materials"] = {
        "+z": {
            "material_id": "pouch-top-seam-proxy",
            "conductivity_w_per_m_k": [k, k, k],
            "damage_onset_k": 410.0,
            "damage_rate_per_s": 0.005,
            "damage_scale_k": 30.0,
        }
    }
    return shell


def cylinder_contents_dims(outer_radius_m: float, outer_length_m: float, wall_m: float) -> list[float]:
    return [outer_radius_m - wall_m, outer_length_m - 2.0 * wall_m]


def cylinder_volume(dims_m: list[float]) -> float:
    return math.pi * dims_m[0] * dims_m[0] * dims_m[1]


def build_presets() -> list[dict]:
    fsri_preset_rel = "examples/contracts/fsri30-material-preset.json"
    fsri_preset = load_json(fsri_preset_rel)
    fsri059_rel = "data/model-registry/records/86a5740ed243f02e84f00d3890330239cabb26c673d28b4a36950faa62675638.json"
    fsri059_record = load_json(fsri059_rel)
    hg2_cuda_1rc_rel = "data/model-registry/reports/hg2-cuda-1rc-20261122.json"
    cat7_cuda_1rc_rel = "data/model-registry/reports/catalog-7cells-cuda-1rc-20261122.json"
    cat7_laws_rel = "examples/battery-models/catalog-commercial-1rc-laws-v1.json"
    cat7_cuda_1rc = load_json(cat7_cuda_1rc_rel)["models"]

    entries = []

    # 1. LG INR18650HG2 (3.0 Ah NMC/SiOx-graphite 18650) — full unified lifecycle preset-v4 (with 1-RC relaxation)
    hg2_base_rel = "examples/battery-models/lg-inr18650hg2-v1.json"
    hg2_shell_rel = "examples/battery-models/lg-inr18650hg2-chamber-shell-response-v1.json"
    hg2_elec_rel = "examples/battery-models/lg-inr18650hg2-25c-charge-validated-v2.json"
    hg2_ftrc_rel = "examples/battery-models/lg-inr18650hg2-ftrc-runaway-v1.json"
    hg2_unified_rel = "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v2.json"
    hg2_base = load_json(hg2_base_rel)
    hg2_shell = load_json(hg2_shell_rel)["parameters"]
    hg2_elec = load_json(hg2_elec_rel)["parameters"]
    hg2_ftrc = load_json(hg2_ftrc_rel)["parameters"]
    hg2_unified = load_json(hg2_unified_rel)
    hg2_wall = float(hg2_ftrc["shell_thickness_m"])
    hg2_dims = cylinder_contents_dims(0.009, 0.065, hg2_wall)
    hg2_vol = cylinder_volume(hg2_dims)
    hg2_cv = math.exp(float(hg2_shell["thermal_parameters"][0]))
    hg2_c_jk = hg2_vol * hg2_cv
    hg2_k_vec = [float(x) for x in hg2_base["thermal"]["contents"]["conductivity_w_per_m_k"]]
    hg2_ocv = open_circuit_mid_v(hg2_elec["soc"], hg2_elec["ocv_v"])
    hg2_conv = copy.deepcopy(hg2_unified["conversion"])
    hg2_electrical = copy.deepcopy(hg2_unified["electrical"])
    hg2_shell_obj = steel_cylinder_shell(
        fsri_preset,
        hg2_wall,
        7800.0,
        500.0,
        15.0,
        float(hg2_base["thermal"]["shell"]["contents_contact_h"]),
    )
    hg2_shell_obj["material_id"] = "lg-hg2-steel-can-150um"
    hg2_shell_obj["contents_connectivity_per_m2"] = copy.deepcopy(hg2_base["thermal"]["shell"]["contents_connectivity_per_m2"])
    hg2_vents = top_vent_law(
        fsri_preset,
        math.pi * hg2_dims[0] ** 2,
        float(hg2_unified["vent"]["opening_pressure_pa"]),
        0.001,
    )
    hg2_vents[0]["channel"]["damage_opening"]["valve"]["pressure_factor"] = float(
        hg2_unified["vent"]["valve_pressure_factor"]
    )
    entries.append({
        "label": "LG INR18650HG2 (18650, 3.0 Ah NMC)",
        "chemistry_family": "NMC811/SiOx-C",
        "nominal_capacity_ah": 3.0,
        "nominal_voltage_v": round(hg2_ocv, 3),
        "qualification_summary": "Candidate (unified lifecycle + 3D CUDA 1-RC): 0.33 K mean RMSE & 14.4 mV V-RMSE across 28 McMaster/KIT cases + KIT aging + HWS-ARC + NREL 64.4kJ runaway.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "lg-inr18650hg2",
            "revision": "preset-v4",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "LG INR18650HG2 3.0 Ah NMC811/SiOx-graphite 18650 unified multi-timescale preset (candidate). "
                    "1) Working electro-thermal (-20..+60 C) with 3D-CUDA-verified 1-RC relaxation: R0 = 20.19 mOhm instantaneous + R1 = 25.86 mOhm relaxing "
                    "(tau = 60.0 s from McMaster 10 s HPPC pulses; R0+R1 = 46.05 mOhm sustained DC matching symmetric KIT cycling calorimetry), "
                    "verified across 28 McMaster dynamic drive cycles (UDDS/HWFET/LA92/US06/Mixed/HPPC/1C) and KIT oil-bath traces on 3D CUDA "
                    "(0.332 K overall shell RMSE; 0.312 K vs 0.569 K DC-only on 20 dynamic drives; 15.5 mV vs 56.2 mV mid-SOC drive voltage RMSE; "
                    "<0.44 mK [2,8,2]->[4,16,4] 3D mesh discrepancy), 7-knot temperature log-response table, 63.7 J/K contents heat capacity and 648.7 W/(m^2 K) shell contact. "
                    "2) Cycling & calendar degradation: KIT lifetime (72-428 d) charge-throughput R1 hazard (8.88e-4 per 3 Ah), "
                    "aged product conductivity ratio (0.05), ~0.55%/yr 25 C calendar storage fade, and temperature-gated SEI branch (inert at 25-45 C). "
                    "3) Adiabatic HWS-ARC self-heating & venting: IFPEN/INERIS (doi:10.3390/wevj10040079) Stage 3 duration (~266 min vs 267 min), "
                    "1.5 MPa safety-vent opening (~165 C), Stage 4 runaway onset (~191 C vs 190 C at 48 C/min), Stage 4 burst (~27.9 s vs 28.5 s) and ~610 C adiabatic peak. "
                    "4) Full runaway calorimetry & casing: NREL BFD v2 (doi:10.1016/j.jpowsour.2024.234106) 150 um steel can without bottom vent, "
                    "64.44 kJ total net runaway+fuel energy (+1.74% vs held-out Run104) and ~9.75 g vented gas+vapor. "
                    "Retains candidate status because non-ejecting solid mesh represents solid ejecta sensible heat in-cell rather than discrete particle flight."
                ),
                "sources": [
                    f"{hg2_base_rel}#sha256={sha256(hg2_base_rel)}",
                    f"{hg2_shell_rel}#sha256={sha256(hg2_shell_rel)}",
                    f"{hg2_elec_rel}#sha256={sha256(hg2_elec_rel)}",
                    f"{hg2_ftrc_rel}#sha256={sha256(hg2_ftrc_rel)}",
                    f"{hg2_unified_rel}#sha256={sha256(hg2_unified_rel)}",
                    f"{hg2_cuda_1rc_rel}#sha256={sha256(hg2_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "cylinder", "dimensions_m": hg2_dims},
            "contents": {
                "material_id": "lg-inr18650hg2-nmc",
                "thermal": {
                    "heat_capacity_j_per_k": hg2_c_jk,
                    "conductivity_w_per_m_k": hg2_k_vec,
                    "bulk_connectivity": copy.deepcopy(hg2_base["thermal"]["contents"]["bulk_connectivity"]),
                },
                "conversion": hg2_conv,
                "electrical": hg2_electrical,
            },
            "shell": hg2_shell_obj,
            "vents": hg2_vents,
        },
    })

    # 2. Panasonic NCR18650B (3.25 / 3.35 Ah NCA 18650)
    ncr_elec_rel = "examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json"
    ncr_shell_rel = "examples/battery-models/panasonic-ncr18650b-shell-response-v1.json"
    ncr_aging_rel = "examples/battery-models/panasonic-ncr18650b-l214-aging-validated-v1.json"
    ncr_elec = load_json(ncr_elec_rel)["parameters"]
    ncr_shell = load_json(ncr_shell_rel)["parameters"]
    ncr_dims = cylinder_contents_dims(0.009, 0.065, 0.0002)
    ncr_vol = cylinder_volume(ncr_dims)
    ncr_cv = math.exp(float(ncr_shell["parameters"][0]))
    ncr_k = math.exp(float(ncr_shell["parameters"][1]))
    ncr_c_jk = ncr_vol * ncr_cv
    ncr_ocv = open_circuit_mid_v(ncr_elec["soc"], ncr_elec["ocv_v"])
    ncr_q_coul = 3.25 * 3600.0
    ncr_elec_v2 = copy.deepcopy(cat7_cuda_1rc["panasonic-ncr18650b"]["electrical_v2"])
    ncr_elec_v2.update(nominal_capacity_coulomb=ncr_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "Panasonic NCR18650B (18650, 3.25 Ah NCA)",
        "chemistry_family": "NCA/C",
        "nominal_capacity_ah": 3.25,
        "nominal_voltage_v": round(ncr_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): fresh RTP25 1-RC (87.9 mOhm DC, tau=77 s, 2.69 K check RMSE) + L03/L214/L217 aging; R1/R2 abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "panasonic-ncr18650b",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Panasonic NCR18650B 18650 preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "Fresh 25 C 2-RC impedance from VVirtual RTP25 characterization is reduced to an optimal DC-preserving "
                    "1-RC law (R_tot = 87.92 mOhm, R0_eff = 46.98 mOhm, R1_eff = 40.94 mOhm, alpha = 0.465656, tau = 77.01 s; "
                    "3.06 mV overpotential RMSE and +0.14% Joule heat error vs full 2-RC, cutting RTP25 3D CUDA shell RMSE "
                    "from 4.15 K to 2.69 K on held-out cell 2_010). Fixed-protocol capacity aging validated separately on L03/L214/L217. "
                    "0.2 mm steel casing, high-temperature R1/R2 kinetics, volatile inventory and top vent rupture are "
                    "disclosed engineering/FSRI proxy priors, not measured NCR18650B abuse calorimetry."
                ),
                "sources": [
                    f"{ncr_elec_rel}#sha256={sha256(ncr_elec_rel)}",
                    f"{ncr_shell_rel}#sha256={sha256(ncr_shell_rel)}",
                    f"{ncr_aging_rel}#sha256={sha256(ncr_aging_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "cylinder", "dimensions_m": ncr_dims},
            "contents": {
                "material_id": "panasonic-ncr18650b-nca",
                "thermal": {
                    "heat_capacity_j_per_k": ncr_c_jk,
                    "conductivity_w_per_m_k": [ncr_k, ncr_k, 10.0 * ncr_k],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, ncr_vol, ncr_c_jk, ncr_q_coul * ncr_ocv),
                "electrical": ncr_elec_v2,
            },
            "shell": steel_cylinder_shell(fsri_preset, 0.0002, 7850.0, 500.0, 15.0, 500.0),
            "vents": top_vent_law(fsri_preset, math.pi * ncr_dims[0] ** 2, 1200000.0, 0.001),
        },
    })

    # 3. Panasonic NCR18650PF (2.9 Ah NCA 18650)
    pf_elec_rel = "examples/battery-models/panasonic-ncr18650pf-electrical-v2.json"
    pf_shell_rel = "examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json"
    pf_elec_25 = load_json(pf_elec_rel)["parameters"]["temperature_groups"]["25degC"]
    pf_shell = load_json(pf_shell_rel)["parameters"]
    pf_dims = cylinder_contents_dims(0.009, 0.065, 0.0002)
    pf_vol = cylinder_volume(pf_dims)
    pf_cv = math.exp(float(pf_shell["parameters"][0]))
    pf_k = math.exp(float(pf_shell["parameters"][1]))
    pf_c_jk = pf_vol * pf_cv
    pf_ocv = open_circuit_mid_v(pf_elec_25["soc"], pf_elec_25["ocv_v"])
    pf_q_coul = 2.9 * 3600.0
    pf_elec_v2 = copy.deepcopy(cat7_cuda_1rc["panasonic-ncr18650pf"]["electrical_v2"])
    pf_elec_v2.update(nominal_capacity_coulomb=pf_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "Panasonic NCR18650PF (18650, 2.9 Ah NCA)",
        "chemistry_family": "NCA/C",
        "nominal_capacity_ah": 2.9,
        "nominal_voltage_v": round(pf_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): -20..45 C 1-RC (56.3 mOhm DC, tau=30 s, 0.69 K mean 3D CUDA drive RMSE); R1/R2 abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "panasonic-ncr18650pf",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Panasonic NCR18650PF 2.9 Ah 18650 preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "25 C 1-RC impedance (R0 = 31.79 mOhm, R1 = 24.53 mOhm, R_tot = 56.32 mOhm, alpha = 0.435490, tau = 30.0 s), "
                    "6-knot multi-temperature log-response (-20..+45 C), contents heat capacity and radial conductivity come from "
                    "McMaster PF characterization and measured-chamber 3D CUDA drive replay (mean RMSE improved from 0.966 K R0-only "
                    "to 0.687 K across US06/HWFTa/HWFTb/UDDS/NN). "
                    "No aging series or PF abuse calorimetry is in the catalog; R1/R2/volatile and vent parameters are disclosed proxy priors."
                ),
                "sources": [
                    f"{pf_elec_rel}#sha256={sha256(pf_elec_rel)}",
                    f"{pf_shell_rel}#sha256={sha256(pf_shell_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "cylinder", "dimensions_m": pf_dims},
            "contents": {
                "material_id": "panasonic-ncr18650pf-nca",
                "thermal": {
                    "heat_capacity_j_per_k": pf_c_jk,
                    "conductivity_w_per_m_k": [pf_k, pf_k, 10.0 * pf_k],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, pf_vol, pf_c_jk, pf_q_coul * pf_ocv),
                "electrical": pf_elec_v2,
            },
            "shell": steel_cylinder_shell(fsri_preset, 0.0002, 7850.0, 500.0, 15.0, 500.0),
            "vents": top_vent_law(fsri_preset, math.pi * pf_dims[0] ** 2, 1200000.0, 0.001),
        },
    })

    # 4. Samsung INR21700-30T (3.0 Ah high-power NMC/NCA 21700)
    s30t_elec_rel = "examples/battery-models/samsung-inr21700-30t-electrical-v2.json"
    s30t_shell_rel = "examples/battery-models/samsung-inr21700-30t-chamber-shell-response-v1.json"
    s30t_aging_rel = "examples/battery-models/samsung-inr21700-30t-cc-aging-validated-v1.json"
    s30t_shell = load_json(s30t_shell_rel)["parameters"]
    s30t_elec = s30t_shell["electrical"]
    s30t_dims = cylinder_contents_dims(0.0105, 0.070, 0.0002)
    s30t_vol = cylinder_volume(s30t_dims)
    s30t_cv = math.exp(float(s30t_shell["thermal_parameters"][0]))
    s30t_k = math.exp(float(s30t_shell["thermal_parameters"][1]))
    s30t_c_jk = s30t_vol * s30t_cv
    s30t_ocv = open_circuit_mid_v(s30t_elec["soc"], s30t_elec["ocv_reference_v"])
    s30t_q_coul = 3.0 * 3600.0
    s30t_elec_v2 = copy.deepcopy(cat7_cuda_1rc["samsung-inr21700-30t"]["electrical_v2"])
    s30t_elec_v2.update(nominal_capacity_coulomb=s30t_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "Samsung INR21700-30T (21700, 3.0 Ah High-Power)",
        "chemistry_family": "NCA-NMC/Si-C",
        "nominal_capacity_ah": 3.0,
        "nominal_voltage_v": round(s30t_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): -10..40 C 1-RC (16.8 mOhm DC, tau=20.5 s, 0.56 K 3D CUDA RMSE) + validated 2.8C aging; R1/R2 abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "samsung-inr21700-30t",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Samsung INR21700-30T 3.0 Ah 21700 cylinder preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "Low internal 1-RC impedance (R0 = 9.23 mOhm, R1 = 7.54 mOhm, R_tot = 16.77 mOhm, alpha = 0.449412, tau = 20.53 s), "
                    "6-knot multi-temperature log-response (-10..+40 C), and 21700 contents heat capacity/radial conductivity come from "
                    "McMaster characterization, cutting 6-case 3D CUDA thermal RMSE from 0.966 K (R0-only) to 0.563 K (US06: 1.97 K -> 0.94 K, "
                    "UDDS: 0.41 K -> 0.28 K). 2.8C CC fast-charge capacity aging passed independent second-cell validation. "
                    "0.2 mm steel shell, R1/R2 runaway kinetics and top vent rupture are volume-scaled proxy priors, not measured 30T abuse calorimetry."
                ),
                "sources": [
                    f"{s30t_elec_rel}#sha256={sha256(s30t_elec_rel)}",
                    f"{s30t_shell_rel}#sha256={sha256(s30t_shell_rel)}",
                    f"{s30t_aging_rel}#sha256={sha256(s30t_aging_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "cylinder", "dimensions_m": s30t_dims},
            "contents": {
                "material_id": "samsung-inr21700-30t-contents",
                "thermal": {
                    "heat_capacity_j_per_k": s30t_c_jk,
                    "conductivity_w_per_m_k": [s30t_k, s30t_k, 12.0 * s30t_k],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, s30t_vol, s30t_c_jk, s30t_q_coul * s30t_ocv),
                "electrical": s30t_elec_v2,
            },
            "shell": steel_cylinder_shell(fsri_preset, 0.0002, 7850.0, 500.0, 15.0, 550.0),
            "vents": top_vent_law(fsri_preset, math.pi * s30t_dims[0] ** 2, 1200000.0, 0.0012),
        },
    })

    # 5. A123 ANR26650M1-B (2.5 Ah LFP 26650)
    a123_elec_rel = "examples/battery-models/a123-anr26650m1-b-electrical-v1.json"
    a123_shell_rel = "examples/battery-models/a123-anr26650m1-b-shell-response-v1.json"
    a123_aging_rel = "examples/battery-models/a123-anr26650m1-b-aging-v3.json"
    a123_elec = load_json(a123_elec_rel)["parameters"]
    a123_shell = load_json(a123_shell_rel)["parameters"]
    a123_dims = cylinder_contents_dims(0.013, 0.065, 0.00025)
    a123_vol = cylinder_volume(a123_dims)
    a123_cv = float(a123_shell["contents_volumetric_capacity_j_m3_k"])
    a123_k = float(a123_shell["contents_conductivity_w_m_k"])
    a123_c_jk = a123_vol * a123_cv
    a123_ocv = open_circuit_mid_v(a123_elec["soc"], a123_elec["ocv_v"])
    a123_q_coul = 2.5 * 3600.0
    a123_elec_v2 = copy.deepcopy(cat7_cuda_1rc["a123-anr26650m1-b"]["electrical_v2"])
    a123_elec_v2.update(nominal_capacity_coulomb=a123_q_coul, charge_acceptance_fraction=0.0)
    a123_conv = proxy_abuse_conversion(fsri_preset, a123_vol, a123_c_jk, a123_q_coul * a123_ocv, net_heat_scale=0.55)
    a123_conv["degradation_reference_k"] = 430.0
    a123_conv["reaction_reference_k"] = 480.0
    entries.append({
        "label": "A123 ANR26650M1-B (26650, 2.5 Ah LFP)",
        "chemistry_family": "LFP/C",
        "nominal_capacity_ah": 2.5,
        "nominal_voltage_v": round(a123_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): fresh 1-RC (42.5 mOhm DC, R0_eff=5.8 mOhm, tau=70.4 s, 0.36 K 3D CUDA RMSE) + WLTP aging; LFP abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "a123-anr26650m1-b",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "A123 ANR26650M1-B 2.5 Ah LFP 26650 cylinder preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "25 C 2-RC impedance from Borealis 23MFNE characterization is reduced to an optimal DC-preserving 1-RC law "
                    "(R_tot = 42.47 mOhm, R0_eff = 5.80 mOhm, R1_eff = 36.67 mOhm, alpha = 0.863431, tau = 70.37 s; +0.006% Joule "
                    "heat discrepancy vs full 2-RC, recovering the 86% diffusive LFP polarization heat missed by R0-only and improving "
                    "3D CUDA shell RMSE across HPPC/Cap_1Ca/Cap_1Cb to 0.105-0.501 K); WLTP aging retained separately. "
                    "High-temperature R1/R2 parameters use a disclosed conservative lower-specific-heat LFP proxy prior, "
                    "not a measured ANR26650M1-B ARC/FTRC test."
                ),
                "sources": [
                    f"{a123_elec_rel}#sha256={sha256(a123_elec_rel)}",
                    f"{a123_shell_rel}#sha256={sha256(a123_shell_rel)}",
                    f"{a123_aging_rel}#sha256={sha256(a123_aging_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "cylinder", "dimensions_m": a123_dims},
            "contents": {
                "material_id": "a123-anr26650m1-b-lfp",
                "thermal": {
                    "heat_capacity_j_per_k": a123_c_jk,
                    "conductivity_w_per_m_k": [a123_k, a123_k, 8.0 * a123_k],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": a123_conv,
                "electrical": a123_elec_v2,
            },
            "shell": steel_cylinder_shell(fsri_preset, 0.00025, 7850.0, 500.0, 15.0, 550.0),
            "vents": top_vent_law(fsri_preset, math.pi * a123_dims[0] ** 2, 1500000.0, 0.0015),
        },
    })

    # 6. Kokam SLPB533459H4 (0.74 Ah NMC/LCO pouch)
    kokam_elec_rel = "examples/battery-models/kokam-slpb533459h4-electrical-v1.json"
    kokam_shell_rel = "examples/battery-models/kokam-slpb533459h4-shell-response-v1.json"
    kokam_aging_rel = "examples/battery-models/kokam-slpb533459h4-aging-validated-v1.json"
    kokam_elec = load_json(kokam_elec_rel)
    kokam_shell = load_json(kokam_shell_rel)["parameters"]
    # Manufacturer outer envelope 33.5 x 59.0 x 5.35 mm, laminate wall 0.1 mm -> contents [X=thickness, Y=width, Z=height]
    kokam_wall = 0.0001
    kokam_dims = [0.00535 - 2 * kokam_wall, 0.0335 - 2 * kokam_wall, 0.059 - 2 * kokam_wall]
    kokam_vol = math.prod(kokam_dims)
    kokam_c_jk = kokam_vol * float(kokam_shell["contents_volumetric_capacity_j_m3_k"])
    kokam_kx = max(0.25, float(kokam_shell["contents_conductivity_w_m_k"]))
    kokam_ocv = open_circuit_mid_v(kokam_elec["soc"], kokam_elec["ocv_v"])
    kokam_q_coul = 0.74 * 3600.0
    kokam_elec_v2 = copy.deepcopy(cat7_cuda_1rc["kokam-slpb533459h4"]["electrical_v2"])
    kokam_elec_v2.update(nominal_capacity_coulomb=kokam_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "Kokam SLPB533459H4 (Pouch, 0.74 Ah)",
        "chemistry_family": "LCO-NMC/C",
        "nominal_capacity_ah": 0.74,
        "nominal_voltage_v": round(kokam_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): 40 C 1-RC (48.8 mOhm DC, tau=300 s, 0.41 K 3D CUDA RMSE) + validated Artemis aging; pouch/abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "kokam-slpb533459h4",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Kokam SLPB533459H4 740 mAh pouch preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation; "
                    "represented as rectangular pouch prism 5.15 x 33.3 x 58.8 mm contents inside 0.1 mm laminate casing "
                    "per manufacturer 5.35 x 33.5 x 59 mm datasheet). "
                    "40 C 1-RC impedance (R0 = 27.05 mOhm, R1 = 21.73 mOhm, R_tot = 48.78 mOhm, alpha = 0.445472, tau = 300.0 s), "
                    "OCV and volumetric heat capacity come from Oxford Battery Degradation Dataset 1 (verified on 3D CUDA across "
                    "Cell1/Cell2/Cell6/Cell7/ExampleDC_C1 with 0.408 K mean RMSE); Artemis protocol capacity aging passed independent validation. "
                    "Laminate shell rupture and R1/R2 thermal-runaway kinetics are disclosed proxy priors."
                ),
                "sources": [
                    f"{kokam_elec_rel}#sha256={sha256(kokam_elec_rel)}",
                    f"{kokam_shell_rel}#sha256={sha256(kokam_shell_rel)}",
                    f"{kokam_aging_rel}#sha256={sha256(kokam_aging_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "prismatic", "dimensions_m": kokam_dims},
            "contents": {
                "material_id": "kokam-slpb533459h4-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": kokam_c_jk,
                    "conductivity_w_per_m_k": [kokam_kx, 15.0, 15.0],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, kokam_vol, kokam_c_jk, kokam_q_coul * kokam_ocv),
                "electrical": kokam_elec_v2,
            },
            "shell": pouch_laminate_shell(fsri_preset, kokam_wall, 1800.0, 1000.0, 0.5, 400.0),
            "vents": top_vent_law(fsri_preset, kokam_dims[0] * kokam_dims[1], 250000.0, 0.0),
        },
    })

    # 7. Turnigy Graphene 5000mAh 65C (5.0 Ah high-rate pouch)
    turn_elec_rel = "examples/battery-models/turnigy-graphene-5000mah-65c-warm-electrical-validated-v1.json"
    turn_shell_rel = "examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json"
    turn_elec = load_json(turn_elec_rel)["parameters"]["25 degC"]
    turn_shell = load_json(turn_shell_rel)["parameters"]
    # Fitted total core heat capacity exp(p0) = 105.4 J/K; single-cell dimensions are unmeasured in Mendeley v1,
    # so use a disclosed proxy single-pouch envelope (9.0 x 44.0 x 135.0 mm contents) matching ~105.4 J/K.
    turn_wall = 0.00015
    turn_dims = [0.009, 0.044, 0.135]
    turn_vol = math.prod(turn_dims)
    turn_c_jk = math.exp(float(turn_shell["parameters"][0]))
    turn_ocv = open_circuit_mid_v(turn_elec["soc"], turn_elec["ocv_v"])
    turn_q_coul = 5.0 * 3600.0
    turn_elec_v2 = copy.deepcopy(cat7_cuda_1rc["turnigy-graphene-5000mah-65c"]["electrical_v2"])
    turn_elec_v2.update(nominal_capacity_coulomb=turn_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "Turnigy Graphene 5000mAh 65C (Pouch, 5.0 Ah)",
        "chemistry_family": "LCO-NMC/Graphene-C",
        "nominal_capacity_ah": 5.0,
        "nominal_voltage_v": round(turn_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): 25/40 C 1-RC (4.29 mOhm DC, tau=4.31 s, 0.72 K 3D CUDA RMSE, 5.7-7.7 mV V-RMSE); envelope/abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "turnigy-graphene-5000mah-65c",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Turnigy Graphene 5000mAh 65C pouch preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "25/40 C ultra-low 1-RC impedance (R0 = 1.56 mOhm, R1 = 2.72 mOhm, R_tot = 4.29 mOhm, alpha = 0.635194, "
                    "tau = 4.31 s, temperature log-slope -0.0395/K) passed whole-drive electrical validation (5.7-7.7 mV RMSE) "
                    "and cut 5-case 3D CUDA thermal RMSE from 1.062 K (R0-only) to 0.722 K; total contents heat capacity (105.4 J/K) "
                    "comes from the warm slab shell fit. Because Mendeley 4fx8cjprxm.1 does not measure single-cell dimensions "
                    "(published specs are 3S packs), the 9 x 44 x 135 mm pouch prism, laminate casing and R1/R2 abuse kinetics "
                    "are disclosed engineering proxies."
                ),
                "sources": [
                    f"{turn_elec_rel}#sha256={sha256(turn_elec_rel)}",
                    f"{turn_shell_rel}#sha256={sha256(turn_shell_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "prismatic", "dimensions_m": turn_dims},
            "contents": {
                "material_id": "turnigy-graphene-5ah-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": turn_c_jk,
                    "conductivity_w_per_m_k": [0.8, 20.0, 20.0],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, turn_vol, turn_c_jk, turn_q_coul * turn_ocv),
                "electrical": turn_elec_v2,
            },
            "shell": pouch_laminate_shell(fsri_preset, turn_wall, 1800.0, 1000.0, 0.5, 450.0),
            "vents": top_vent_law(fsri_preset, turn_dims[0] * turn_dims[1], 250000.0, 0.0),
        },
    })

    # 8. LG E66 (65 Ah EV pouch cell, Porsche Taycan donor)
    e66_elec_rel = "examples/battery-models/lg-e66-electrical-v4.json"
    e66_mod_rel = "examples/calibration/lg-e66-module-response-candidate-v2.json"
    e66_elec = load_json(e66_elec_rel)["parameters"]["temperature_groups"]["25degC"]
    # Disclosed large-format EV pouch proxy envelope (14.5 x 98 x 300 mm contents ~ 0.426 L, C_contents = 950 J/K)
    e66_wall = 0.0002
    e66_dims = [0.0145, 0.098, 0.300]
    e66_vol = math.prod(e66_dims)
    e66_c_jk = 950.0
    e66_ocv = open_circuit_mid_v(e66_elec["soc"], e66_elec["ocv_v"])
    e66_q_coul = 65.0 * 3600.0
    e66_elec_v2 = copy.deepcopy(cat7_cuda_1rc["lg-e66"]["electrical_v2"])
    e66_elec_v2.update(nominal_capacity_coulomb=e66_q_coul, charge_acceptance_fraction=0.0)
    entries.append({
        "label": "LG E66 EV Pouch (Taycan donor, 65 Ah NMC)",
        "chemistry_family": "NMC/C",
        "nominal_capacity_ah": 65.0,
        "nominal_voltage_v": round(e66_ocv, 3),
        "qualification_summary": "Candidate (1-RC + 3D CUDA): -20..40 C 65 Ah 1-RC (2.83 mOhm DC, R0_eff=0.81 mOhm, tau=73.3 s, 4.8 mV vs 2-RC); geometry/C/abuse proxies.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "lg-e66",
            "revision": "preset-v2",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "LG E66 65 Ah EV pouch preset (candidate, preset-v2 with 3D-CUDA-verified 1-RC relaxation). "
                    "25 C 2-RC impedance from Borealis SP3/7JP3NM donor-cell characterization inside a Porsche Taycan module "
                    "is reduced to an optimal DC-preserving 1-RC law (R_tot = 2.83 mOhm, R0_eff = 0.81 mOhm, R1_eff = 2.02 mOhm, "
                    "alpha = 0.712402, tau = 73.33 s; 4.79 mV overpotential RMSE and +0.21% Joule error vs full 2-RC) with "
                    "6-knot multi-temperature log-response (-20..+40 C), 65 Ah nominal capacity and OCV midpoint. "
                    "Single-cell physical dimensions, absolute heat capacity (950 J/K), pouch laminate and R1/R2 abuse kinetics "
                    "are disclosed engineering proxy priors because the source tests the cell inside the vehicle module without cell teardown."
                ),
                "sources": [
                    f"{e66_elec_rel}#sha256={sha256(e66_elec_rel)}",
                    f"{e66_mod_rel}#sha256={sha256(e66_mod_rel)}",
                    f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}",
                    f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}",
                    f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
                ],
            },
            "geometry": {"kind": "prismatic", "dimensions_m": e66_dims},
            "contents": {
                "material_id": "lg-e66-nmc-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": e66_c_jk,
                    "conductivity_w_per_m_k": [1.0, 25.0, 25.0],
                    "bulk_connectivity": copy.deepcopy(fsri_preset["thermal"]["bulk_connectivity"]),
                },
                "conversion": proxy_abuse_conversion(fsri_preset, e66_vol, e66_c_jk, e66_q_coul * e66_ocv),
                "electrical": e66_elec_v2,
            },
            "shell": pouch_laminate_shell(fsri_preset, e66_wall, 1800.0, 1000.0, 0.5, 500.0),
            "vents": top_vent_law(fsri_preset, e66_dims[0] * e66_dims[1], 220000.0, 0.0),
        },
    })

    # 9. FSRI30 Reference 18650 (selected self-heating runaway reference 059, harmonized volatile species)
    fsri059 = copy.deepcopy(fsri059_record["parameters"])
    fsri059["id"] = "fsri30-18650-selfheat059"
    fsri059["revision"] = "preset-v1"
    # Use the common volatile species constants so mixed-model assemblies in the editor never fail species equality,
    # while keeping the selected 059 R1/R2/ISC/thermal parameters explicit.
    fsri059_liq = float(fsri059["contents"]["conversion"]["volatile_phase"]["initial_mass_kg"])
    fsri059["contents"]["conversion"]["volatile_phase"] = common_volatile(fsri059_liq)
    # Ensure total heat capacity strictly exceeds reactant + liquid capacity (20g*1000 + 5g*1800 = 29.0 < 35.6 J/K).
    fsri059["vents"] = top_vent_law(
        fsri_preset,
        math.pi * float(fsri059["geometry"]["dimensions_m"][0]) ** 2,
        600000.0,
        0.001,
    )
    fsri059["contents"]["electrical"] = {
        "resistance_ohm": 0.035,
        "reference_temperature_k": 298.15,
        "min_resistance_ohm": 0.005,
        "max_resistance_ohm": 0.5,
        "nominal_capacity_coulomb": 3.2 * 3600.0,
        "charge_acceptance_fraction": 0.0,
    }
    fsri059["provenance"] = {
        "status": "mixed",
        "notes": (
            "User-selected FSRI 30-cell 18650 self-heating thermal-runaway constitutive profile (059) packaged as a "
            "reusable single-cell preset with a top vent and common gas-network volatile constants (liquid_cp=1800, "
            "vapor Qchem=3.5 MJ/kg) for multi-model editor compatibility. Byte-exact 30-cell fixture remains in "
            "examples/contracts/fsri30-selfheat-selected-059.json."
        ),
        "sources": [
            f"{fsri059_rel}#sha256={sha256(fsri059_rel)}",
            "examples/contracts/fsri30-selfheat-selected-059.json",
            "https://doi.org/10.5281/zenodo.7244850",
        ],
    }
    entries.append({
        "label": "FSRI-30 Reference 18650 (Self-Heat Runaway 059)",
        "chemistry_family": "NCA-NMC/C (UL 9540A 18650)",
        "nominal_capacity_ah": 3.2,
        "nominal_voltage_v": 3.65,
        "qualification_summary": "User-selected 30-cell self-heating runaway reference (059) with ISC + R1/R2 kinetics.",
        "model": fsri059,
    })

    return entries


def write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    entries = build_presets()
    catalog_rows = []
    for item in entries:
        model = item["model"]
        filename = f"{model['id']}.json"
        target = out_dir / filename
        write_atomic(target, model)
        rel = str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target)
        catalog_rows.append({
            "id": model["id"],
            "revision": model["revision"],
            "label": item["label"],
            "chemistry_family": item["chemistry_family"],
            "geometry_kind": model["geometry"]["kind"],
            "dimensions_m": model["geometry"]["dimensions_m"],
            "nominal_capacity_ah": item["nominal_capacity_ah"],
            "nominal_voltage_v": item["nominal_voltage_v"],
            "qualification_summary": item["qualification_summary"],
            "path": rel,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
    catalog = {
        "format": "battery-sim.battery-catalog",
        "version": 1,
        "description": "Ready-to-use battery material presets (`battery-sim.battery` v1) for the Experiment Editor and contract scenarios.",
        "models": catalog_rows,
    }
    write_atomic(out_dir / "catalog.json", catalog)
    print(json.dumps({"exported": len(catalog_rows), "catalog": str(out_dir / "catalog.json")}, indent=2))


if __name__ == "__main__":
    main()
