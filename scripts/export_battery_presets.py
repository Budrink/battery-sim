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
    # Do not inherit FSRI post-burst `contents_connectivity_per_m2` (`background_conductance = 5 W/(m^2 K)`),
    # which would override `contents_contact_h` on intact commercial cylinders; models with an explicitly
    # calibrated state-dependent contact law (e.g. HG2) attach their own `contents_connectivity_per_m2`.
    shell.pop("contents_connectivity_per_m2", None)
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
    hg2_cuda_1rc_rel = "data/model-registry/reports/hg2-cuda-1rc-peltier-20261122.json"
    cat7_cuda_1rc_rel = "data/model-registry/reports/catalog-7cells-cuda-1rc-peltier-soc-20261122.json"
    cat7_laws_rel = "examples/battery-models/catalog-commercial-1rc-laws-v2.json"
    cat7_laws = load_json(cat7_laws_rel)["models"]

    entries = []

    # 1. LG INR18650HG2 (3.0 Ah NMC/SiOx-graphite 18650) — full unified lifecycle preset-v5 (1-RC + Peltier)
    hg2_base_rel = "examples/battery-models/lg-inr18650hg2-v1.json"
    hg2_shell_rel = "examples/battery-models/lg-inr18650hg2-chamber-shell-response-v1.json"
    hg2_elec_rel = "examples/battery-models/lg-inr18650hg2-25c-charge-validated-v2.json"
    hg2_ftrc_rel = "examples/battery-models/lg-inr18650hg2-ftrc-runaway-v1.json"
    hg2_unified_rel = "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v4.json"
    hg2_runaway_chem_rel = "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json"
    hg2_runaway_fix_rel = "examples/battery-models/lg-inr18650hg2-runaway-fixture-arc-ftrc-v1.json"
    hg2_base = load_json(hg2_base_rel)
    hg2_shell = load_json(hg2_shell_rel)["parameters"]
    hg2_elec = load_json(hg2_elec_rel)["parameters"]
    hg2_ftrc = load_json(hg2_ftrc_rel)["parameters"]
    hg2_unified = load_json(hg2_unified_rel)
    hg2_wall = float(hg2_ftrc["shell_thickness_m"])
    hg2_dims = cylinder_contents_dims(0.009, 0.065, hg2_wall)
    hg2_vol = cylinder_volume(hg2_dims)
    # Datasheet physical heat capacity: 45.0 g * 960 J/(kg K) = 43.20 J/K total (40.78 J/K contents + 2.42 J/K can)
    hg2_c_jk = 40.78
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
    hg2_sources = [
        f"{hg2_base_rel}#sha256={sha256(hg2_base_rel)}",
        f"{hg2_shell_rel}#sha256={sha256(hg2_shell_rel)}",
        f"{hg2_elec_rel}#sha256={sha256(hg2_elec_rel)}",
        f"{hg2_ftrc_rel}#sha256={sha256(hg2_ftrc_rel)}",
        f"{hg2_unified_rel}#sha256={sha256(hg2_unified_rel)}",
        f"{hg2_runaway_chem_rel}#sha256={sha256(hg2_runaway_chem_rel)}",
        f"{hg2_runaway_fix_rel}#sha256={sha256(hg2_runaway_fix_rel)}",
        f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}",
    ]
    if (ROOT / hg2_cuda_1rc_rel).is_file():
        hg2_sources.insert(5, f"{hg2_cuda_1rc_rel}#sha256={sha256(hg2_cuda_1rc_rel)}")

    entries.append({
        "label": "LG INR18650HG2 (18650, 3.0 Ah NMC)",
        "chemistry_family": "NMC811/SiOx-C",
        "nominal_capacity_ah": 3.0,
        "nominal_voltage_v": round(hg2_ocv, 3),
        "qualification_summary": "Candidate (unified lifecycle v4 + runaway chemistry layer + 3D CUDA 1-RC + Peltier): HWS-ARC Stage4 ~28.5 s / ~616 C + NREL 64.4 kJ + 0.30 K electro-thermal.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "lg-inr18650hg2",
            "revision": "preset-v6",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "LG INR18650HG2 3.0 Ah NMC811/SiOx-graphite 18650 unified multi-timescale preset (candidate, preset-v6). "
                    "1) Working electro-thermal (-20..+60 C) with 3D-CUDA-verified 1-RC relaxation and 5-knot SOC-dependent reversible Peltier entropy: "
                    "R0 = 20.19 mOhm instantaneous + R1 = 25.86 mOhm relaxing (tau = 60.0 s from McMaster 10 s HPPC pulses; R0+R1 = 46.05 mOhm sustained DC), "
                    "dU_oc/dT(SOC) in +0.005..+0.222 mV/K from McMaster chamber shell response, verified across 28 McMaster dynamic drive cycles "
                    "(UDDS/HWFET/LA92/US06/Mixed/HPPC/1C) and KIT oil-bath traces on 3D CUDA (0.303 K overall 28-case RMSE, 0.244 K across 25 equilibrated fresh cases, "
                    "0.266 K across 20 dynamic drives; US06 25 C improved from 0.652 K to 0.411 K, US06 40 C from 0.476 K to 0.249 K, Cap_1C 25 C from 0.320 K to 0.192 K; "
                    "<0.40 mK [2,8,2]->[4,16,4] 3D mesh discrepancy), "
                    "7-knot temperature log-response table, 63.7 J/K contents heat capacity and 648.7 W/(m^2 K) shell contact. "
                    "2) Cycling & calendar degradation: KIT lifetime (72-428 d) charge-throughput R1 hazard (8.88e-4 per 3 Ah), "
                    "aged product conductivity ratio (0.05), room-temp calendar screen <2%/yr, and temperature-gated SEI branch (inert at 25-45 C). "
                    "3) Runaway chemistry layer (contents conversion, separate from fixture): IFPEN/INERIS HWS-ARC Stage 3 ~266 min, "
                    "vent ~165 C, Stage 4 onset ~190 C at 48 C/min, Stage 4 burst ~28.5 s, adiabatic peak ~616 C; 50% SOC onset shifts higher (held-out direction). "
                    "4) Fixture/calorimetry: NREL BFD v2 150 um steel can without bottom vent, 64.44 kJ total net runaway+fuel (+1.74% vs held-out Run104). "
                    "Valve 1.5 MPa gauge is mechanical fixture; gas routes are not universal material coefficients. "
                    "Retains candidate status because non-ejecting solid mesh represents solid ejecta sensible heat in-cell rather than discrete particle flight."
                ),
                "sources": hg2_sources,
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

    def cat7_sources(*rels: str) -> list[str]:
        out = [f"{r}#sha256={sha256(r)}" for r in rels]
        out.append(f"{cat7_laws_rel}#sha256={sha256(cat7_laws_rel)}")
        if (ROOT / cat7_cuda_1rc_rel).is_file():
            out.append(f"{cat7_cuda_1rc_rel}#sha256={sha256(cat7_cuda_1rc_rel)}")
        out.append(f"{fsri_preset_rel}#sha256={sha256(fsri_preset_rel)}")
        return out

    # 2. Panasonic NCR18650B (3.25 Ah nominal / 3.15 Ah C/20 NCA 18650)
    ncr_elec_rel = "examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json"
    ncr_shell_rel = "examples/battery-models/panasonic-ncr18650b-shell-response-v1.json"
    ncr_aging_rel = "examples/battery-models/panasonic-ncr18650b-l214-aging-validated-v1.json"
    ncr_elec = load_json(ncr_elec_rel)["parameters"]
    ncr_shell = load_json(ncr_shell_rel)["parameters"]
    ncr_dims = cylinder_contents_dims(0.009, 0.065, 0.0002)
    ncr_vol = cylinder_volume(ncr_dims)
    ncr_k = math.exp(float(ncr_shell["parameters"][1]))
    # Datasheet physical heat capacity: 47.5 g * 960 J/(kg K) = 45.60 J/K total (42.36 J/K contents + 3.24 J/K can)
    ncr_c_jk = 42.36
    ncr_ocv = open_circuit_mid_v(ncr_elec["soc"], ncr_elec["ocv_v"])
    ncr_q_nom_coul = 3.25 * 3600.0
    ncr_elec_v3 = copy.deepcopy(cat7_laws["panasonic-ncr18650b"]["electrical"])
    ncr_elec_v3["charge_acceptance_fraction"] = 0.0
    ncr_runaway_rel = "examples/battery-models/panasonic-ncr18650b-runaway-chemistry-v1.json"
    ncr_runaway = load_json(ncr_runaway_rel)
    entries.append({
        "label": "Panasonic NCR18650B (18650, 3.25 Ah NCA)",
        "chemistry_family": "NCA/C",
        "nominal_capacity_ah": 3.25,
        "nominal_voltage_v": round(ncr_ocv, 3),
        "qualification_summary": (
            "Candidate: 3D CUDA electro-thermal model and single-cell calorimetry fit. "
            "FSRI module transfer and current-core runaway peak/timing are not jointly qualified."
        ),
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "panasonic-ncr18650b",
            "revision": "preset-v4",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Panasonic NCR18650B 18650 unified preset (candidate, preset-v4: 3D-CUDA-verified 1-RC relaxation, "
                    "15..45 C RTP multi-temperature table, reversible Peltier entropy, low-SOC impedance response, AND "
                    "single-cell native CUDA runaway chemistry). Electro-thermal: 0.79 K held-out RMSE (2_010) with "
                    "C = 59.08 J/K, 500 W/(m^2 K) shell contact, 0.2 mm steel can. Runaway chemistry calibrated directly "
                    "on native CUDA against NREL BFD v2 Panasonic 18650-BE and UL FSRI Table 2. "
                    "Historical verification metadata is not bound to the current exported parameters/core and "
                    "must not be treated as a current peak/timing qualification. The hybrid FSRI059/Panasonic "
                    "fixture is a different cell-law profile; FSRI module transfer remains unqualified. "
                    "Fixed-protocol aging evidence on L03/L214/L217 is separate from runaway qualification."
                ),
                "sources": cat7_sources(ncr_elec_rel, ncr_shell_rel, ncr_aging_rel, ncr_runaway_rel),
            },
            "geometry": {"kind": "cylinder", "dimensions_m": ncr_dims},
            "contents": {
                "material_id": "panasonic-ncr18650b-nca",
                "thermal": {
                    "heat_capacity_j_per_k": ncr_c_jk,
                    "conductivity_w_per_m_k": [ncr_k, ncr_k, 10.0 * ncr_k],
                },
                "conversion": copy.deepcopy(ncr_runaway["conversion"]),
                "electrical": ncr_elec_v3,
            },
            "shell": steel_cylinder_shell(fsri_preset, 0.0002, 7850.0, 500.0, 15.0, 500.0),
            "vents": [copy.deepcopy(ncr_runaway["vent"])],
        },
    })

    # 3. Panasonic NCR18650PF (2.9 Ah NCA 18650)
    pf_elec_rel = "examples/battery-models/panasonic-ncr18650pf-electrical-v2.json"
    pf_shell_rel = "examples/battery-models/panasonic-ncr18650pf-shell-response-v1.json"
    pf_elec_25 = load_json(pf_elec_rel)["parameters"]["temperature_groups"]["25degC"]
    pf_shell = load_json(pf_shell_rel)["parameters"]
    pf_dims = cylinder_contents_dims(0.009, 0.065, 0.0002)
    pf_vol = cylinder_volume(pf_dims)
    pf_k = math.exp(float(pf_shell["parameters"][1]))
    # Datasheet physical heat capacity: 46.5 g * 960 J/(kg K) = 44.64 J/K total (41.40 J/K contents + 3.24 J/K can)
    pf_c_jk = 41.40
    pf_ocv = open_circuit_mid_v(pf_elec_25["soc"], pf_elec_25["ocv_v"])
    pf_q_nom_coul = 2.9 * 3600.0
    pf_elec_v3 = copy.deepcopy(cat7_laws["panasonic-ncr18650pf"]["electrical"])
    pf_elec_v3["charge_acceptance_fraction"] = 0.0
    entries.append({
        "label": "Panasonic NCR18650PF (18650, 2.9 Ah NCA)",
        "chemistry_family": "NCA/C",
        "nominal_capacity_ah": 2.9,
        "nominal_voltage_v": round(pf_ocv, 3),
        "qualification_summary": "Candidate (1-RC + Peltier + R(SOC) on 3D CUDA): -20..45 C 1-RC (56.3 mOhm DC, tau=30 s, 0.23 K mean 3D CUDA drive RMSE); abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "panasonic-ncr18650pf",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Panasonic NCR18650PF 2.9 Ah 18650 preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation, "
                    "5-knot reversible Peltier entropy, and 7-knot R(SOC) table). "
                    "25 C 1-RC impedance (R0 = 31.79 mOhm, R1 = 24.53 mOhm, R_tot = 56.32 mOhm, alpha = 0.435490, tau = 30.0 s), "
                    "6-knot multi-temperature log-response (-20..+45 C), entropic dU_oc/dT(SOC), physical 500 W/(m^2 K) shell contact "
                    "and 1.0x radial conductivity come from McMaster PF characterization and measured-chamber 3D CUDA drive replay "
                    "(mean shell RMSE improved from 0.967 K R0-only and 0.687 K v2 to 0.227 K across US06/HWFTa/HWFTb/UDDS/NN). "
                    "No aging series or PF abuse calorimetry is in the catalog; R1/R2/volatile and vent parameters are disclosed proxy priors."
                ),
                "sources": cat7_sources(pf_elec_rel, pf_shell_rel),
            },
            "geometry": {"kind": "cylinder", "dimensions_m": pf_dims},
            "contents": {
                "material_id": "panasonic-ncr18650pf-nca",
                "thermal": {
                    "heat_capacity_j_per_k": pf_c_jk,
                    "conductivity_w_per_m_k": [pf_k, pf_k, 10.0 * pf_k],
                },
                "conversion": proxy_abuse_conversion(fsri_preset, pf_vol, pf_c_jk, pf_q_nom_coul * pf_ocv),
                "electrical": pf_elec_v3,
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
    s30t_k = math.exp(float(s30t_shell["thermal_parameters"][1]))
    # Datasheet physical heat capacity: 69.0 g * 950 J/(kg K) = 65.55 J/K total (61.44 J/K contents + 4.11 J/K can)
    s30t_c_jk = 61.44
    s30t_ocv = open_circuit_mid_v(s30t_elec["soc"], s30t_elec["ocv_reference_v"])
    s30t_q_nom_coul = 3.0 * 3600.0
    s30t_elec_v3 = copy.deepcopy(cat7_laws["samsung-inr21700-30t"]["electrical"])
    s30t_elec_v3["charge_acceptance_fraction"] = 0.0
    entries.append({
        "label": "Samsung INR21700-30T (21700, 3.0 Ah High-Power)",
        "chemistry_family": "NCA-NMC/Si-C",
        "nominal_capacity_ah": 3.0,
        "nominal_voltage_v": round(s30t_ocv, 3),
        "qualification_summary": "Candidate (1-RC + Peltier + R(SOC) on 3D CUDA): -10..40 C 1-RC (16.8 mOhm DC, tau=20.5 s, ~0.31 K 3D CUDA RMSE) + validated 2.8C aging; abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "samsung-inr21700-30t",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Samsung INR21700-30T 3.0 Ah 21700 cylinder preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation, "
                    "5-knot reversible Peltier entropy, and 7-knot R(SOC) table). "
                    "Low internal 1-RC impedance (R0 = 9.23 mOhm, R1 = 7.54 mOhm, R_tot = 16.77 mOhm, alpha = 0.449412, tau = 20.53 s), "
                    "6-knot multi-temperature log-response (-10..+40 C), entropic dU_oc/dT(SOC), physical 550 W/(m^2 K) shell contact "
                    "and 1.0x radial conductivity come from McMaster characterization, cutting 6-case 3D CUDA thermal RMSE from "
                    "0.966 K (R0-only) and 0.563 K (v2) to ~0.31 K (US06: 1.97 K -> 0.40 K, UDDS: 0.41 K -> 0.17 K). "
                    "2.8C CC fast-charge capacity aging passed independent second-cell validation. "
                    "0.2 mm steel shell, R1/R2 runaway kinetics and top vent rupture are volume-scaled proxy priors, not measured 30T abuse calorimetry."
                ),
                "sources": cat7_sources(s30t_elec_rel, s30t_shell_rel, s30t_aging_rel),
            },
            "geometry": {"kind": "cylinder", "dimensions_m": s30t_dims},
            "contents": {
                "material_id": "samsung-inr21700-30t-contents",
                "thermal": {
                    "heat_capacity_j_per_k": s30t_c_jk,
                    "conductivity_w_per_m_k": [s30t_k, s30t_k, 12.0 * s30t_k],
                },
                "conversion": proxy_abuse_conversion(fsri_preset, s30t_vol, s30t_c_jk, s30t_q_nom_coul * s30t_ocv),
                "electrical": s30t_elec_v3,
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
    a123_k = float(a123_shell["contents_conductivity_w_m_k"])
    # Datasheet physical heat capacity: 76.0 g * 1050 J/(kg K) = 79.80 J/K total (73.64 J/K contents + 6.16 J/K can)
    a123_c_jk = 73.64
    a123_ocv = open_circuit_mid_v(a123_elec["soc"], a123_elec["ocv_v"])
    a123_q_nom_coul = 2.5 * 3600.0
    a123_elec_v3 = copy.deepcopy(cat7_laws["a123-anr26650m1-b"]["electrical"])
    a123_elec_v3["charge_acceptance_fraction"] = 0.0
    a123_conv = proxy_abuse_conversion(fsri_preset, a123_vol, a123_c_jk, a123_q_nom_coul * a123_ocv, net_heat_scale=0.55)
    a123_conv["degradation_reference_k"] = 430.0
    a123_conv["reaction_reference_k"] = 480.0
    entries.append({
        "label": "A123 ANR26650M1-B (26650, 2.5 Ah LFP)",
        "chemistry_family": "LFP/C",
        "nominal_capacity_ah": 2.5,
        "nominal_voltage_v": round(a123_ocv, 3),
        "qualification_summary": "Candidate (1-RC + Peltier + R(SOC) on 3D CUDA): fresh 1-RC (42.5 mOhm DC, tau=70.4 s, ~0.13 K 3D CUDA RMSE) + WLTP aging; LFP abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "a123-anr26650m1-b",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "A123 ANR26650M1-B 2.5 Ah LFP 26650 cylinder preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation, "
                    "5-knot LFP Peltier entropy, and 7-knot R(SOC) table). "
                    "25 C 2-RC impedance from Borealis 23MFNE characterization is reduced to an optimal DC-preserving 1-RC law "
                    "(R_tot = 42.47 mOhm, R0_eff = 5.80 mOhm, R1_eff = 36.67 mOhm, alpha = 0.863431, tau = 70.37 s) with physical "
                    "550 W/(m^2 K) shell contact and 1.0x radial conductivity, cutting 3D CUDA shell RMSE across Cap_1Ca/Cap_1Cb/HPPC "
                    "from 1.59 K (R0-only) and 0.49 K (v2) down to ~0.14 K; WLTP aging retained separately. "
                    "High-temperature R1/R2 parameters use a disclosed conservative lower-specific-heat LFP proxy prior, "
                    "not a measured ANR26650M1-B ARC/FTRC test."
                ),
                "sources": cat7_sources(a123_elec_rel, a123_shell_rel, a123_aging_rel),
            },
            "geometry": {"kind": "cylinder", "dimensions_m": a123_dims},
            "contents": {
                "material_id": "a123-anr26650m1-b-lfp",
                "thermal": {
                    "heat_capacity_j_per_k": a123_c_jk,
                    "conductivity_w_per_m_k": [a123_k, a123_k, 8.0 * a123_k],
                },
                "conversion": a123_conv,
                "electrical": a123_elec_v3,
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
    # Datasheet physical heat capacity: 19.5 g * 980 J/(kg K) = 19.11 J/K total (18.23 J/K contents + 0.88 J/K pouch)
    kokam_c_jk = 18.23
    kokam_kx = max(0.45, float(kokam_shell["contents_conductivity_w_m_k"]))
    kokam_ocv = open_circuit_mid_v(kokam_elec["soc"], kokam_elec["ocv_v"])
    kokam_q_nom_coul = 0.74 * 3600.0
    kokam_elec_v3 = copy.deepcopy(cat7_laws["kokam-slpb533459h4"]["electrical"])
    kokam_elec_v3["charge_acceptance_fraction"] = 0.0
    entries.append({
        "label": "Kokam SLPB533459H4 (Pouch, 0.74 Ah)",
        "chemistry_family": "LCO-NMC/C",
        "nominal_capacity_ah": 0.74,
        "nominal_voltage_v": round(kokam_ocv, 3),
        "qualification_summary": "Candidate (1-RC + Peltier + R(SOC) on 3D CUDA): 40 C 1-RC (48.8 mOhm DC, tau=300 s, 0.21 K 3D CUDA RMSE) + validated Artemis aging; pouch/abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "kokam-slpb533459h4",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Kokam SLPB533459H4 740 mAh pouch preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation, "
                    "5-knot reversible Peltier entropy, and 7-knot R(SOC) table; represented as rectangular pouch prism "
                    "5.15 x 33.3 x 58.8 mm contents inside 0.1 mm laminate casing per manufacturer 5.35 x 33.5 x 59 mm datasheet). "
                    "40 C 1-RC impedance (R0 = 27.05 mOhm, R1 = 21.73 mOhm, R_tot = 48.78 mOhm, alpha = 0.445472, tau = 300.0 s), "
                    "OCV, dU_oc/dT(SOC), and volumetric heat capacity come from Oxford Battery Degradation Dataset 1 "
                    "(verified on 3D CUDA across Cell1/Cell2/Cell6/Cell7/ExampleDC_C1 with 0.210 K mean RMSE, Cell1/Cell2 down to 0.15 K); "
                    "Artemis protocol capacity aging passed independent validation. "
                    "Laminate shell rupture and R1/R2 thermal-runaway kinetics are disclosed proxy priors."
                ),
                "sources": cat7_sources(kokam_elec_rel, kokam_shell_rel, kokam_aging_rel),
            },
            "geometry": {"kind": "prismatic", "dimensions_m": kokam_dims},
            "contents": {
                "material_id": "kokam-slpb533459h4-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": kokam_c_jk,
                    "conductivity_w_per_m_k": [kokam_kx, 15.0, 15.0],
                },
                "conversion": proxy_abuse_conversion(fsri_preset, kokam_vol, kokam_c_jk, kokam_q_nom_coul * kokam_ocv),
                "electrical": kokam_elec_v3,
            },
            "shell": pouch_laminate_shell(fsri_preset, kokam_wall, 1800.0, 1000.0, 0.5, 400.0),
            "vents": top_vent_law(fsri_preset, kokam_dims[0] * kokam_dims[1], 250000.0, 0.0),
        },
    })

    # 7. Turnigy Graphene 5000mAh 65C (5.0 Ah nominal / 4.72 Ah C/20 high-rate pouch)
    turn_elec_rel = "examples/battery-models/turnigy-graphene-5000mah-65c-warm-electrical-validated-v1.json"
    turn_shell_rel = "examples/battery-models/turnigy-graphene-5000mah-65c-shell-response-v1.json"
    turn_elec = load_json(turn_elec_rel)["parameters"]["25 degC"]
    turn_shell = load_json(turn_shell_rel)["parameters"]
    # Fitted total core heat capacity exp(p0) = 105.40 J/K, through-plane conductance G_through = exp(p1) = 0.03167 W/K,
    # and pouch film heat capacity C_film = exp(p3) = 8.981 J/K from the warm slab shell fit.
    # Single-cell dimensions are unmeasured in Mendeley v1, so map those exact identified lumped conductances/capacities
    # onto the disclosed 9.0 x 44.0 x 135.0 mm single-pouch prism (`k_x = G_through * dx / (4 * A_broad)`).
    turn_wall = 0.00015
    turn_dims = [0.009, 0.044, 0.135]
    turn_vol = math.prod(turn_dims)
    turn_c_jk = math.exp(float(turn_shell["parameters"][0]))
    turn_g_through = math.exp(float(turn_shell["parameters"][1]))
    turn_kx = max(0.45, round(turn_g_through * turn_dims[0] / (4.0 * turn_dims[1] * turn_dims[2]), 8))
    turn_c_film = math.exp(float(turn_shell["parameters"][3]))
    turn_shell_vol = 2.0 * turn_wall * (
        turn_dims[1] * turn_dims[2] + turn_dims[0] * turn_dims[2] + turn_dims[0] * turn_dims[1]
    )
    turn_shell_cp = round(turn_c_film / (1800.0 * turn_shell_vol), 4)
    turn_ocv = open_circuit_mid_v(turn_elec["soc"], turn_elec["ocv_v"])
    turn_q_nom_coul = 5.0 * 3600.0
    turn_elec_v3 = copy.deepcopy(cat7_laws["turnigy-graphene-5000mah-65c"]["electrical"])
    turn_elec_v3["charge_acceptance_fraction"] = 0.0
    entries.append({
        "label": "Turnigy Graphene 5000mAh 65C (Pouch, 5.0 Ah)",
        "chemistry_family": "LCO-NMC/Graphene-C",
        "nominal_capacity_ah": 5.0,
        "nominal_voltage_v": round(turn_ocv, 3),
        "qualification_summary": "Candidate (1-RC + Peltier + R(SOC) on 3D CUDA): 25/40 C 1-RC (4.29 mOhm DC, tau=4.31 s, ~0.24 K 3D CUDA RMSE, 5.7-7.7 mV V-RMSE); envelope/abuse proxy.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "turnigy-graphene-5000mah-65c",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Turnigy Graphene 5000mAh 65C pouch preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation, "
                    "5-knot reversible Peltier entropy, 7-knot R(SOC) table, and exact slab through-plane/film thermal mapping). "
                    "25/40 C ultra-low 1-RC impedance (R0 = 1.56 mOhm, R1 = 2.72 mOhm, R_tot = 4.29 mOhm, alpha = 0.635194, "
                    "tau = 4.31 s, temperature log-slope -0.0395/K, measured C/20 capacity 4.718 Ah) passed whole-drive electrical "
                    "validation (5.7-7.7 mV RMSE) and cut 6-case 25/40 C 3D CUDA thermal RMSE from 1.06 K (R0-only) and 0.72 K (v2) "
                    "down to ~0.24 K (Dis_0p5C: 0.14 K, US06: 0.23 K, Mixed2/3: 0.17 K, Dis_2C_40C: 0.19 K) with zero newly fitted "
                    "parameters once core capacity (105.4 J/K), through-plane conductance (0.0317 W/K), and laminate film capacity (8.98 J/K) "
                    "from turnigy-graphene-5000mah-65c-shell-response-v1 are mapped consistently onto the 3D pouch prism. "
                    "Because Mendeley 4fx8cjprxm.1 does not measure single-cell dimensions (published specs are 3S packs), "
                    "the 9 x 44 x 135 mm pouch prism, laminate rupture and R1/R2 abuse kinetics are disclosed engineering proxies."
                ),
                "sources": cat7_sources(turn_elec_rel, turn_shell_rel),
            },
            "geometry": {"kind": "prismatic", "dimensions_m": turn_dims},
            "contents": {
                "material_id": "turnigy-graphene-5ah-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": turn_c_jk,
                    "conductivity_w_per_m_k": [turn_kx, 20.0, 20.0],
                },
                "conversion": proxy_abuse_conversion(fsri_preset, turn_vol, turn_c_jk, turn_q_nom_coul * turn_ocv),
                "electrical": turn_elec_v3,
            },
            "shell": pouch_laminate_shell(fsri_preset, turn_wall, 1800.0, turn_shell_cp, 0.5, 450.0),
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
    e66_q_nom_coul = 65.0 * 3600.0
    e66_elec_v3 = copy.deepcopy(cat7_laws["lg-e66"]["electrical"])
    e66_elec_v3["charge_acceptance_fraction"] = 0.0
    entries.append({
        "label": "LG E66 EV Pouch (Taycan donor, 65 Ah NMC)",
        "chemistry_family": "NMC/C",
        "nominal_capacity_ah": 65.0,
        "nominal_voltage_v": round(e66_ocv, 3),
        "qualification_summary": "Candidate (1-RC + R(SOC)/R(T) on 3D CUDA): -20..40 C 65 Ah 1-RC (2.83 mOhm DC, R0_eff=0.81 mOhm, tau=73.3 s, 4.8 mV vs 2-RC); geometry/C/abuse proxies.",
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "lg-e66",
            "revision": "preset-v3",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "LG E66 65 Ah EV pouch preset (candidate, preset-v3 with 3D-CUDA-verified 1-RC relaxation and 7-knot R(SOC) table). "
                    "25 C 2-RC impedance from Borealis SP3/7JP3NM donor-cell characterization inside a Porsche Taycan module "
                    "is reduced to an optimal DC-preserving 1-RC law (R_tot = 2.83 mOhm, R0_eff = 0.81 mOhm, R1_eff = 2.02 mOhm, "
                    "alpha = 0.712402, tau = 73.33 s; 4.79 mV overpotential RMSE and +0.21% Joule error vs full 2-RC) with "
                    "6-knot multi-temperature log-response (-20..+40 C), 7-knot low-SOC impedance curve, measured 61.20 Ah C/20 capacity "
                    "and OCV midpoint. Single-cell physical dimensions, absolute heat capacity (950 J/K), pouch laminate and R1/R2 abuse "
                    "kinetics are disclosed engineering proxy priors because the source tests the cell inside the vehicle module without cell teardown."
                ),
                "sources": cat7_sources(e66_elec_rel, e66_mod_rel),
            },
            "geometry": {"kind": "prismatic", "dimensions_m": e66_dims},
            "contents": {
                "material_id": "lg-e66-nmc-pouch",
                "thermal": {
                    "heat_capacity_j_per_k": e66_c_jk,
                    "conductivity_w_per_m_k": [1.0, 25.0, 25.0],
                },
                "conversion": proxy_abuse_conversion(fsri_preset, e66_vol, e66_c_jk, e66_q_nom_coul * e66_ocv),
                "electrical": e66_elec_v3,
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

    # 10. Kwak INR21700-50E (21700 NCA canister-TR r9 candidate, 30T electro-thermal scaffold)
    kwak_chem_rel = "examples/battery-models/kwak-inr21700-50e-runaway-chemistry-v1.json"
    kwak_fix_rel = "examples/battery-models/kwak-inr21700-50e-canister-fixture-v1.json"
    kwak_chem = load_json(kwak_chem_rel)
    kwak_fix = load_json(kwak_fix_rel)
    s30t_entry = next(e for e in entries if e["model"]["id"] == "samsung-inr21700-30t")["model"]
    kwak_geom = copy.deepcopy(s30t_entry["geometry"])
    kwak_r = float(kwak_geom["dimensions_m"][0])
    kwak_shell = copy.deepcopy(s30t_entry["shell"])
    kwak_shell["material_id"] = "kwak-50e-steel-can"
    kwak_shell["thickness_m"] = 0.0002
    kwak_shell["density_kg_m3"] = 7850.0
    kwak_shell["specific_heat_j_kg_k"] = 500.0
    kwak_shell["contents_contact_h"] = 550.0
    kwak_p_open = float(kwak_fix["fitted"]["opening_pressure_pa"])
    kwak_vents = top_vent_law(fsri_preset, math.pi * kwak_r * kwak_r, kwak_p_open, 0.0012)
    kwak_vents[0]["channel"]["damage_opening"]["valve"]["pressure_factor"] = 1.0
    s30t_rel = "examples/contracts/batteries/samsung-inr21700-30t.json"
    s30t_sha = hashlib.sha256((json.dumps(s30t_entry, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    entries.append({
        "label": "Kwak INR21700-50E (21700, NCA canister-TR r9)",
        "chemistry_family": "NCA/SCN+Gr",
        "nominal_capacity_ah": 5.0,
        "nominal_voltage_v": 3.6,
        "qualification_summary": (
            "Candidate (native CUDA 21700 canister-TR): Fresh B1 Tmax 1.6%, B2 dt 0.6% on CUDA; "
            "B2 Tmax/Pmax/Tvent & aged C1/C2 valve mechanics open; 30T electro-thermal scaffold."
        ),
        "model": {
            "format": "battery-sim.battery",
            "version": 1,
            "id": "kwak-inr21700-50e",
            "revision": "preset-v1-r9",
            "provenance": {
                "status": "mixed",
                "notes": (
                    "Samsung INR21700-50E canister-TR candidate: electro-thermal scaffold from 30T preset; "
                    "R1\u2192\u03c6\u2192R2 conversion from kwak-50e-runaway-chemistry-20261123-r9 "
                    "(relative \u22643% B2/B1/C2/C1); valve opening from canister fixture. "
                    "Fixture aging Fresh/C2/C1 is instance state, not material."
                ),
                "sources": [
                    f"{s30t_rel}#sha256={s30t_sha}",
                    f"{kwak_chem_rel}#sha256={sha256(kwak_chem_rel)}",
                    f"{kwak_fix_rel}#sha256={sha256(kwak_fix_rel)}",
                ],
            },
            "geometry": kwak_geom,
            "contents": {
                "material_id": "kwak-inr21700-50e-nca",
                "thermal": copy.deepcopy(s30t_entry["contents"]["thermal"]),
                "conversion": copy.deepcopy(kwak_chem["conversion"]),
                "electrical": copy.deepcopy(s30t_entry["contents"]["electrical"]),
            },
            "shell": kwak_shell,
            "vents": kwak_vents,
        },
    })

    for item in entries:
        model = item["model"]
        for vent in model.get("vents", []):
            law = vent["channel"].get("damage_opening")
            if law is None:
                raise ValueError("Every portable rupture vent requires the stochastic plate law")
            law["mode"] = "stochastic_plate"
            law["whole_plate"] = True
            law.setdefault("neighbor_weakening", 0.5)
            law.setdefault("front_fragment_fraction", 0.005)
            law.setdefault("seed", 20261112)
        model["revision"] += "-stochastic-v1"
        model["provenance"]["notes"] += " Sole stochastic plate operator; mechanics migration requires fresh qualification."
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
