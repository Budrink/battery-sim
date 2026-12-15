#!/usr/bin/env python3
"""
Apply Wave 2 calibrated chemistry-family laws to the battery catalog:
  - Upgrades existing proxy presets:
      kokam-slpb533459h4.json         -> preset-v4-lco-r1r2
      turnigy-graphene-5000mah-65c.json -> preset-v4-lco-r1r2
  - Adds Wave 2 chemistry-family donor presets for universal datasheet builder:
      lto-scib-23ah-prismatic.json    -> preset-v1-lto-scib-r1r2-1rc
      nmc111-18650-2200mah.json       -> preset-v1-nmc111-r1r2
      nmc532-18650-2600mah.json       -> preset-v1-nmc532-r1r2
      nmc622-prismatic-50ah.json      -> preset-v1-nmc622-r1r2
      lco-18650-2600mah.json          -> preset-v1-lco-r1r2
  - Syncs examples/contracts/batteries/catalog.json with exact SHA256 hashes.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/home/konstantin/work/battery-sim")
BAT_DIR = ROOT / "examples/contracts/batteries"
WAVE2_NMC_LCO = ROOT / "data/calibration/wave2-nmc-lco-r1-r2-20261212-r1.json"
WAVE2_LTO = ROOT / "data/calibration/lto-scib-23ah-20261212-r1.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def src_ref(rel: str) -> str:
    p = ROOT / rel
    return f"{rel}#sha256={sha256_file(p)}"


def write_json(path: Path, obj: dict):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def apply_r1r2_params(conv: dict, params: dict, gas_yield: float):
    conv["net_heat_j_per_kg"] = round(params["net_heat_j_per_kg"], 2)
    conv["degradation_rate_per_s"] = params["degradation_rate_per_s"]
    conv["degradation_reference_k"] = params["degradation_reference_k"]
    conv["degradation_activation_j_per_mol"] = round(params["degradation_activation_j_per_mol"], 2)
    conv["reaction_rate_per_s"] = params["reaction_rate_per_s"]
    conv["reaction_reference_k"] = params["reaction_reference_k"]
    conv["reaction_activation_j_per_mol"] = round(params["reaction_activation_j_per_mol"], 2)
    conv["precursor_yield"] = round(params["precursor_yield"], 6)
    conv["gas_yield"] = gas_yield
    conv["gas_yield_max"] = gas_yield
    conv["gas_chemical_fraction"] = params["gas_chemical_fraction"]


def make_steel_18650_shell():
    return {
        "material_id": "steel-can-prior",
        "thickness_m": 0.0002,
        "density_kg_m3": 7850.0,
        "specific_heat_j_kg_k": 500.0,
        "conductivity_w_per_m_k": [15.0, 15.0, 15.0],
        "contents_contact_h": 550.0,
        "seam_contact_h": 1000.0,
        "damage_onset_k": 900.0,
        "damage_rate_per_s": 0.001,
        "damage_scale_k": 40.0,
        "destroyed_conductance_factor": 0.1,
        "face_materials": {
            "+z": {
                "material_id": "cylinder-top-cap-proxy",
                "conductivity_w_per_m_k": [15.0, 15.0, 15.0],
                "damage_onset_k": 450.0,
                "damage_rate_per_s": 0.001,
                "damage_scale_k": 40.0,
            },
            "-z": {
                "material_id": "cylinder-bottom-can-proxy",
                "conductivity_w_per_m_k": [15.0, 15.0, 15.0],
                "damage_onset_k": 900.0,
                "damage_rate_per_s": 0.0,
                "damage_scale_k": 40.0,
            },
        },
    }


def make_al_prismatic_shell():
    return {
        "material_id": "aluminum-can-prismatic-prior",
        "thickness_m": 0.0005,
        "density_kg_m3": 2700.0,
        "specific_heat_j_kg_k": 900.0,
        "conductivity_w_per_m_k": [160.0, 160.0, 160.0],
        "contents_contact_h": 650.0,
        "seam_contact_h": 1200.0,
        "damage_onset_k": 850.0,
        "damage_rate_per_s": 0.001,
        "damage_scale_k": 40.0,
        "destroyed_conductance_factor": 0.1,
        "face_materials": {
            "+z": {
                "material_id": "prismatic-top-lid-proxy",
                "conductivity_w_per_m_k": [160.0, 160.0, 160.0],
                "damage_onset_k": 500.0,
                "damage_rate_per_s": 0.001,
                "damage_scale_k": 40.0,
            },
        },
    }


def make_cyl_vent(r_m: float, p_open_pa: float = 1500000.0):
    return [
        {
            "id": "top",
            "port_suffix": "case:+z:outer",
            "channel": {
                "kind": "rupture",
                "opening_pressure_pa": p_open_pa,
                "strength_reference_k": 298.15,
                "strength_temperature_scale_k": 1000.0,
                "discharge_coefficient": 0.7,
                "damage_opening": {
                    "mode": "stochastic_plate",
                    "area_rate_per_s": 5.0,
                    "pressure_exponent": 1.0,
                    "max_damage_step": 0.005,
                    "fracture_energy_j_per_m2": 500.0,
                    "whole_plate": True,
                    "valve": {
                        "center_m": [0.0, 0.0],
                        "radius_m": round(min(0.0015, 0.25 * r_m), 6),
                        "pressure_factor": 0.4,
                    },
                    "neighbor_weakening": 0.5,
                    "front_fragment_fraction": 0.005,
                    "seed": 20261212,
                },
                "area_m2": math.pi * r_m * r_m,
            },
        }
    ]


def make_prismatic_vent(dx_m: float, dy_m: float, p_open_pa: float = 800000.0):
    valve_r = round(0.25 * 0.5 * min(dx_m, dy_m), 6)
    return [
        {
            "id": "top",
            "port_suffix": "case:+z:outer",
            "channel": {
                "kind": "rupture",
                "opening_pressure_pa": p_open_pa,
                "strength_reference_k": 298.15,
                "strength_temperature_scale_k": 1000.0,
                "discharge_coefficient": 0.7,
                "damage_opening": {
                    "mode": "stochastic_plate",
                    "area_rate_per_s": 5.0,
                    "pressure_exponent": 1.0,
                    "max_damage_step": 0.005,
                    "fracture_energy_j_per_m2": 500.0,
                    "whole_plate": True,
                    "valve": {
                        "center_m": [0.0, 0.0],
                        "radius_m": valve_r,
                        "pressure_factor": 0.45,
                    },
                    "neighbor_weakening": 0.5,
                    "front_fragment_fraction": 0.005,
                    "seed": 20261212,
                },
                "area_m2": dx_m * dy_m,
            },
        }
    ]


def main():
    w2 = json.loads(WAVE2_NMC_LCO.read_text())
    lto = json.loads(WAVE2_LTO.read_text())

    ref_w2 = src_ref("data/calibration/wave2-nmc-lco-r1-r2-20261212-r1.json")
    ref_lto = src_ref("data/calibration/lto-scib-23ah-20261212-r1.json")
    ref_rwth = src_ref("data/experiments/rwth-tr-database-2026/source-manifest.json")
    ref_hann = src_ref("data/experiments/hannover-scib-23ah-lto-2025/source-manifest.json")
    ref_elsner = src_ref("data/experiments/elsner-nmc622-prismatic-2025/source-manifest.json")
    ref_kit4680 = src_ref("data/experiments/kit-arc-4680-ohneseit-2025/source-manifest.json")

    lco_p = w2["chemistries"]["LCO"]["params"]
    nmc111_p = w2["chemistries"]["NMC111"]["params"]
    nmc532_p = w2["chemistries"]["NMC532"]["params"]
    nmc622_p = w2["chemistries"]["NMC622"]["params"]
    lto_el = lto["electrical"]
    lto_th = lto["thermal_abuse"]

    # 1. Upgrade kokam-slpb533459h4.json -> preset-v4-lco-r1r2
    kokam_path = BAT_DIR / "kokam-slpb533459h4.json"
    kokam = json.loads(kokam_path.read_text())
    kokam["revision"] = "preset-v4-lco-r1r2"
    kokam["provenance"]["status"] = "mixed"
    kokam["provenance"]["notes"] = (
        "Kokam SLPB533459H4 740 mAh pouch preset (candidate, preset-v4-lco-r1r2: 3D-CUDA-verified Oxford 40 C "
        "1-RC impedance R0=27.05 mOhm, R1=21.73 mOhm, R_tot=48.78 mOhm, tau=300 s, 5-knot Peltier entropy, "
        "7-knot R(SOC), 0.210 K 3D CUDA RMSE, validated Artemis aging; upgraded from generic FSRI proxy to "
        "scalable LCO-family R1/R2 thermal runaway law anchored to RWTH LCO n=108 + NREL Sanyo 18650-A calorimetry: "
        "T1~116 C, T2~195 C, Tmax~666 C, 0% SOC non-explosive). Laminate rupture and LCO-family transfer remain "
        "disclosed mixed transfer until cell-specific ARC waveforms are acquired."
    )
    kokam["provenance"]["sources"] = [
        s for s in kokam["provenance"]["sources"] if "fsri30-material-preset" not in s
    ] + [ref_w2, ref_rwth]
    apply_r1r2_params(kokam["contents"]["conversion"], lco_p, gas_yield=0.165)
    write_json(kokam_path, kokam)

    # 2. Upgrade turnigy-graphene-5000mah-65c.json -> preset-v4-lco-r1r2
    turnigy_path = BAT_DIR / "turnigy-graphene-5000mah-65c.json"
    turnigy = json.loads(turnigy_path.read_text())
    turnigy["revision"] = "preset-v4-lco-r1r2"
    turnigy["provenance"]["status"] = "mixed"
    turnigy["provenance"]["notes"] = (
        "Turnigy Graphene 5000mAh 65C pouch preset (candidate, preset-v4-lco-r1r2: Mendeley 25/40 C ultra-low "
        "1-RC impedance R0=1.56 mOhm, R1=2.72 mOhm, R_tot=4.29 mOhm, tau=4.31 s, 5.7-7.7 mV V-RMSE, ~0.24 K 3D "
        "CUDA RMSE with 5-knot Peltier and 7-knot R(SOC); upgraded from generic FSRI proxy to scalable LCO-family "
        "R1/R2 thermal runaway law anchored to RWTH LCO n=108 + NREL Sanyo 18650-A calorimetry). Envelope and "
        "LCO-family abuse transfer remain disclosed mixed transfer."
    )
    turnigy["provenance"]["sources"] = [
        s for s in turnigy["provenance"]["sources"] if "fsri30-material-preset" not in s
    ] + [ref_w2, ref_rwth]
    apply_r1r2_params(turnigy["contents"]["conversion"], lco_p, gas_yield=0.165)
    write_json(turnigy_path, turnigy)

    # 3. Create lto-scib-23ah-prismatic.json (Toshiba SCiB 23 Ah LTO)
    lto_m_active = 0.3039
    lto_m_vol = 0.0304
    lto_preset = {
        "format": "battery-sim.battery",
        "version": 1,
        "id": "lto-scib-23ah-prismatic",
        "revision": "preset-v1-lto-scib-r1r2-1rc",
        "provenance": {
            "status": "mixed",
            "notes": (
                "Toshiba SCiB 23 Ah LTO (NMC/LTO) aluminum prismatic donor preset (21 x 116 x 106 mm outer, 550 g, "
                "2.265 V nominal). 1-RC + R(SOC) + OCV electrical model directly calibrated on Hannover SCiB-23Ah-01 "
                "(-24.5..-238 W up to 100 A / 4.35 C) and blindly validated on independent cell SCiB-23Ah-02 "
                "(10.5281/zenodo.14214783: R_DC=1.970 mOhm, R0=0.433 mOhm, R1=1.537 mOhm, tau=4.87 s; SOC>=12% "
                "holdout RMSE 16.29 mV / 0.7%). Temperature slope (-0.022/K) and conservative LTO R1/R2 thermal "
                "runaway law (T1~127 C, T2~222 C, mild Tmax~388 C at 69 C/min; 0% SOC benign) are anchored to RWTH "
                "Global TR DB LTO records (Zheng 2018 Toshiba, Huang 2016, Kvasha 2018, Barone 2021) and disclosed "
                "as mixed transfer until raw LTO ARC time-series are added."
            ),
            "sources": [ref_lto, ref_hann, ref_rwth],
        },
        "geometry": {
            "kind": "prismatic",
            "dimensions_m": [0.020, 0.115, 0.105],
        },
        "contents": {
            "material_id": "lto-scib-nmc-lto-prismatic",
            "thermal": {
                "heat_capacity_j_per_k": 523.6,
                "conductivity_w_per_m_k": [1.4, 22.0, 22.0],
            },
            "conversion": {
                "chemistry": "r1-r2-r3",
                "mass_kg": lto_m_active,
                "reactant_cp": 900.0,
                "activated_cp": 900.0,
                "residue_cp": 800.0,
                "net_heat_j_per_kg": round(lto_th["net_heat_j_per_kg"], 2),
                "degradation_rate_per_s": lto_th["degradation_rate_per_s"],
                "degradation_reference_k": lto_th["degradation_reference_k"],
                "degradation_activation_j_per_mol": round(lto_th["degradation_activation_j_per_mol"], 2),
                "reaction_rate_per_s": lto_th["reaction_rate_per_s"],
                "reaction_reference_k": lto_th["reaction_reference_k"],
                "reaction_activation_j_per_mol": round(lto_th["reaction_activation_j_per_mol"], 2),
                "precursor_yield": round(lto_th["precursor_yield"], 6),
                "gas_yield": 0.145,
                "gas_yield_max": 0.145,
                "gas_chemical_fraction": lto_th["gas_chemical_fraction"],
                "residue_conductivity": [1.0, 1.0, 1.0],
                "volatile_phase": {
                    "initial_mass_kg": lto_m_vol,
                    "liquid_cp": 1800.0,
                    "density_kg_m3": 1200.0,
                    "latent_j_per_kg": 500000.0,
                    "boiling_temperature_k": 400.0,
                    "saturation_reference_pa": 101325.0,
                    "vapor_specific_r": 287.0,
                    "relaxation_per_s": 10.0,
                    "chemical_j_per_kg": 3500000.0,
                },
                "full_charge_energy_j": round(23.0 * lto_el["u_nom_v"] * 3600.0, 2),
            },
            "electrical": {
                "resistance_ohm": round(lto_el["resistance_ohm"], 8),
                "polarization_resistance_fraction": round(lto_el["polarization_resistance_fraction"], 6),
                "polarization_tau_s": round(lto_el["polarization_tau_s"], 4),
                "reference_temperature_k": 298.15,
                "temperature_log_slope_per_k": lto_el["temperature_log_slope_per_k"],
                "min_resistance_ohm": 0.0002,
                "max_resistance_ohm": 0.05,
                "soc_log_response": [[round(k, 4), round(v, 6)] for k, v in lto_el["soc_log_response"]],
                "initial_soc_fraction": 1.0,
                "nominal_capacity_coulomb": 82800.0,
                "charge_acceptance_fraction": 0.0,
            },
        },
        "shell": make_al_prismatic_shell(),
        "vents": make_prismatic_vent(0.020, 0.115, p_open_pa=800000.0),
    }
    write_json(BAT_DIR / "lto-scib-23ah-prismatic.json", lto_preset)

    # 4. Create nmc111-18650-2200mah.json
    nmc111_preset = {
        "format": "battery-sim.battery",
        "version": 1,
        "id": "nmc111-18650-2200mah",
        "revision": "preset-v1-nmc111-r1r2",
        "provenance": {
            "status": "mixed",
            "notes": (
                "NMC111/Graphite 18650 2.2 Ah donor preset (44 g, 3.65 V) for datasheet builder chemistry-family "
                "selection. Scalable intensive NMC111 R1/R2 thermal runaway law calibrated on RWTH Global TR DB "
                "NMC111 (50/50 train/holdout split, n=77 TR / 39 ARC; T2~207 C, Tmax~665 C, 50% SOC 512 C, 0% SOC "
                "subcritical) and NREL FTRC v2 low-Ni calorimetry anchors (MOLiCEL 18650-J / Samsung 26J). "
                "Electro-thermal 1-RC parameters are representative 18650 NMC111 scaffold values (disclosed mixed)."
            ),
            "sources": [ref_w2, ref_rwth],
        },
        "geometry": {"kind": "cylinder", "dimensions_m": [0.0088, 0.0646]},
        "contents": {
            "material_id": "nmc111-graphite-18650",
            "thermal": {
                "heat_capacity_j_per_k": 41.8,
                "conductivity_w_per_m_k": [1.5, 1.5, 18.0],
            },
            "conversion": {
                "chemistry": "r1-r2-r3",
                "mass_kg": 0.0249,
                "reactant_cp": 900.0,
                "activated_cp": 900.0,
                "residue_cp": 800.0,
                "net_heat_j_per_kg": 0.0,
                "degradation_rate_per_s": 0.0,
                "degradation_reference_k": 430.0,
                "degradation_activation_j_per_mol": 0.0,
                "reaction_rate_per_s": 0.0,
                "reaction_reference_k": 480.0,
                "reaction_activation_j_per_mol": 0.0,
                "precursor_yield": 0.0,
                "gas_yield": 0.18,
                "gas_yield_max": 0.18,
                "gas_chemical_fraction": 0.50,
                "residue_conductivity": [1.0, 1.0, 1.0],
                "volatile_phase": {
                    "initial_mass_kg": 0.00274,
                    "liquid_cp": 1800.0,
                    "density_kg_m3": 1200.0,
                    "latent_j_per_kg": 500000.0,
                    "boiling_temperature_k": 400.0,
                    "saturation_reference_pa": 101325.0,
                    "vapor_specific_r": 287.0,
                    "relaxation_per_s": 10.0,
                    "chemical_j_per_kg": 3500000.0,
                },
                "full_charge_energy_j": round(2.2 * 3.65 * 3600.0, 2),
            },
            "electrical": {
                "resistance_ohm": 0.042,
                "polarization_resistance_fraction": 0.40,
                "polarization_tau_s": 25.0,
                "reference_temperature_k": 298.15,
                "temperature_log_slope_per_k": -0.028,
                "min_resistance_ohm": 0.005,
                "max_resistance_ohm": 0.5,
                "soc_log_response": [
                    [0.0, 0.55], [0.05, 0.35], [0.1, 0.22], [0.2, 0.08],
                    [0.5, 0.0], [0.8, -0.04], [1.0, 0.02],
                ],
                "initial_soc_fraction": 1.0,
                "nominal_capacity_coulomb": 7920.0,
                "charge_acceptance_fraction": 0.0,
            },
        },
        "shell": make_steel_18650_shell(),
        "vents": make_cyl_vent(0.0088),
    }
    apply_r1r2_params(nmc111_preset["contents"]["conversion"], nmc111_p, gas_yield=0.18)
    write_json(BAT_DIR / "nmc111-18650-2200mah.json", nmc111_preset)

    # 5. Create nmc532-18650-2600mah.json
    nmc532_preset = {
        "format": "battery-sim.battery",
        "version": 1,
        "id": "nmc532-18650-2600mah",
        "revision": "preset-v1-nmc532-r1r2",
        "provenance": {
            "status": "mixed",
            "notes": (
                "NMC532/Graphite 18650 2.6 Ah donor preset (45 g, 3.65 V) for datasheet builder chemistry-family "
                "selection. Scalable intensive NMC532 R1/R2 thermal runaway law calibrated on RWTH Global TR DB "
                "NMC532 (50/50 train/holdout split, n=132 TR / 45 ARC; T2~197 C, Tmax~676 C vs holdout 678.5 C, "
                "50% SOC 510 C, 0% SOC subcritical) and NREL FTRC v2 mid-Ni calorimetry (Samsung 18650-26J / "
                "Soteria Control). Electro-thermal 1-RC parameters are representative 18650 NMC532 scaffold values."
            ),
            "sources": [ref_w2, ref_rwth],
        },
        "geometry": {"kind": "cylinder", "dimensions_m": [0.0088, 0.0646]},
        "contents": {
            "material_id": "nmc532-graphite-18650",
            "thermal": {
                "heat_capacity_j_per_k": 43.0,
                "conductivity_w_per_m_k": [1.5, 1.5, 18.0],
            },
            "conversion": {
                "chemistry": "r1-r2-r3",
                "mass_kg": 0.0254,
                "reactant_cp": 900.0,
                "activated_cp": 900.0,
                "residue_cp": 800.0,
                "net_heat_j_per_kg": 0.0,
                "degradation_rate_per_s": 0.0,
                "degradation_reference_k": 430.0,
                "degradation_activation_j_per_mol": 0.0,
                "reaction_rate_per_s": 0.0,
                "reaction_reference_k": 480.0,
                "reaction_activation_j_per_mol": 0.0,
                "precursor_yield": 0.0,
                "gas_yield": 0.185,
                "gas_yield_max": 0.185,
                "gas_chemical_fraction": 0.52,
                "residue_conductivity": [1.0, 1.0, 1.0],
                "volatile_phase": {
                    "initial_mass_kg": 0.0028,
                    "liquid_cp": 1800.0,
                    "density_kg_m3": 1200.0,
                    "latent_j_per_kg": 500000.0,
                    "boiling_temperature_k": 400.0,
                    "saturation_reference_pa": 101325.0,
                    "vapor_specific_r": 287.0,
                    "relaxation_per_s": 10.0,
                    "chemical_j_per_kg": 3500000.0,
                },
                "full_charge_energy_j": round(2.6 * 3.65 * 3600.0, 2),
            },
            "electrical": {
                "resistance_ohm": 0.036,
                "polarization_resistance_fraction": 0.42,
                "polarization_tau_s": 22.0,
                "reference_temperature_k": 298.15,
                "temperature_log_slope_per_k": -0.029,
                "min_resistance_ohm": 0.004,
                "max_resistance_ohm": 0.4,
                "soc_log_response": [
                    [0.0, 0.55], [0.05, 0.35], [0.1, 0.22], [0.2, 0.08],
                    [0.5, 0.0], [0.8, -0.04], [1.0, 0.02],
                ],
                "initial_soc_fraction": 1.0,
                "nominal_capacity_coulomb": 9360.0,
                "charge_acceptance_fraction": 0.0,
            },
        },
        "shell": make_steel_18650_shell(),
        "vents": make_cyl_vent(0.0088),
    }
    apply_r1r2_params(nmc532_preset["contents"]["conversion"], nmc532_p, gas_yield=0.185)
    write_json(BAT_DIR / "nmc532-18650-2600mah.json", nmc532_preset)

    # 6. Create nmc622-prismatic-50ah.json
    nmc622_preset = {
        "format": "battery-sim.battery",
        "version": 1,
        "id": "nmc622-prismatic-50ah",
        "revision": "preset-v1-nmc622-r1r2",
        "provenance": {
            "status": "mixed",
            "notes": (
                "NMC622/Graphite 50 Ah EV prismatic donor preset (PHEV2-class 27 x 148 x 91 mm outer aluminum can, "
                "860 g, 3.65 V). Scalable intensive NMC622 R1/R2 thermal runaway law calibrated on RWTH Global TR DB "
                "NMC622 (50/50 train/holdout split, n=74 TR / 19 ARC; T2~188 C vs holdout ALL 192 C, Tmax~670 C vs "
                "holdout 687 C; 50% SOC 504 C, 0% SOC subcritical), cross-checked against KIT 4680 NMC ES-ARC "
                "(T_1=142.8 vs 137.4-140.1 C, T2_10=173.3 vs 170.6-171.4 C) and Elsner 2025 NMC622 prismatic STA. "
                "Electro-thermal 1-RC parameters are representative 50 Ah EV prismatic scaffold values."
            ),
            "sources": [ref_w2, ref_rwth, ref_elsner, ref_kit4680],
        },
        "geometry": {"kind": "prismatic", "dimensions_m": [0.026, 0.147, 0.090]},
        "contents": {
            "material_id": "nmc622-graphite-prismatic",
            "thermal": {
                "heat_capacity_j_per_k": 815.3,
                "conductivity_w_per_m_k": [1.2, 22.0, 22.0],
            },
            "conversion": {
                "chemistry": "r1-r2-r3",
                "mass_kg": 0.4862,
                "reactant_cp": 900.0,
                "activated_cp": 900.0,
                "residue_cp": 800.0,
                "net_heat_j_per_kg": 0.0,
                "degradation_rate_per_s": 0.0,
                "degradation_reference_k": 430.0,
                "degradation_activation_j_per_mol": 0.0,
                "reaction_rate_per_s": 0.0,
                "reaction_reference_k": 480.0,
                "reaction_activation_j_per_mol": 0.0,
                "precursor_yield": 0.0,
                "gas_yield": 0.19,
                "gas_yield_max": 0.19,
                "gas_chemical_fraction": 0.53,
                "residue_conductivity": [1.0, 1.0, 1.0],
                "volatile_phase": {
                    "initial_mass_kg": 0.0535,
                    "liquid_cp": 1800.0,
                    "density_kg_m3": 1200.0,
                    "latent_j_per_kg": 500000.0,
                    "boiling_temperature_k": 400.0,
                    "saturation_reference_pa": 101325.0,
                    "vapor_specific_r": 287.0,
                    "relaxation_per_s": 10.0,
                    "chemical_j_per_kg": 3500000.0,
                },
                "full_charge_energy_j": round(50.0 * 3.65 * 3600.0, 2),
            },
            "electrical": {
                "resistance_ohm": 0.0014,
                "polarization_resistance_fraction": 0.45,
                "polarization_tau_s": 30.0,
                "reference_temperature_k": 298.15,
                "temperature_log_slope_per_k": -0.030,
                "min_resistance_ohm": 0.00015,
                "max_resistance_ohm": 0.05,
                "soc_log_response": [
                    [0.0, 0.45], [0.05, 0.30], [0.1, 0.18], [0.2, 0.06],
                    [0.5, 0.0], [0.8, -0.03], [1.0, 0.02],
                ],
                "initial_soc_fraction": 1.0,
                "nominal_capacity_coulomb": 180000.0,
                "charge_acceptance_fraction": 0.0,
            },
        },
        "shell": make_al_prismatic_shell(),
        "vents": make_prismatic_vent(0.026, 0.147, p_open_pa=700000.0),
    }
    apply_r1r2_params(nmc622_preset["contents"]["conversion"], nmc622_p, gas_yield=0.19)
    write_json(BAT_DIR / "nmc622-prismatic-50ah.json", nmc622_preset)

    # 7. Create lco-18650-2600mah.json
    lco_preset = {
        "format": "battery-sim.battery",
        "version": 1,
        "id": "lco-18650-2600mah",
        "revision": "preset-v1-lco-r1r2",
        "provenance": {
            "status": "mixed",
            "notes": (
                "LCO/Graphite 18650 2.6 Ah donor preset (45 g, 3.70 V) for datasheet builder chemistry-family "
                "selection. Scalable intensive LCO R1/R2 thermal runaway law calibrated on RWTH Global TR DB LCO "
                "(50/50 train/holdout split, n=108 TR / 22 ARC; T1=115.6 vs holdout 127 C, T2=195.3 vs holdout "
                "ARC 188 C, Tmax=665.9 C; 0% SOC Tmax=297 C at 44.7 C/min non-explosive) and NREL FTRC v2 "
                "Sanyo 18650-A calorimetry anchor. Electro-thermal 1-RC parameters are representative 18650 LCO "
                "scaffold values (disclosed mixed)."
            ),
            "sources": [ref_w2, ref_rwth],
        },
        "geometry": {"kind": "cylinder", "dimensions_m": [0.0088, 0.0646]},
        "contents": {
            "material_id": "lco-graphite-18650",
            "thermal": {
                "heat_capacity_j_per_k": 39.5,
                "conductivity_w_per_m_k": [1.5, 1.5, 18.0],
            },
            "conversion": {
                "chemistry": "r1-r2-r3",
                "mass_kg": 0.0254,
                "reactant_cp": 900.0,
                "activated_cp": 900.0,
                "residue_cp": 800.0,
                "net_heat_j_per_kg": 0.0,
                "degradation_rate_per_s": 0.0,
                "degradation_reference_k": 430.0,
                "degradation_activation_j_per_mol": 0.0,
                "reaction_rate_per_s": 0.0,
                "reaction_reference_k": 480.0,
                "reaction_activation_j_per_mol": 0.0,
                "precursor_yield": 0.0,
                "gas_yield": 0.165,
                "gas_yield_max": 0.165,
                "gas_chemical_fraction": 0.48,
                "residue_conductivity": [1.0, 1.0, 1.0],
                "volatile_phase": {
                    "initial_mass_kg": 0.0028,
                    "liquid_cp": 1800.0,
                    "density_kg_m3": 1200.0,
                    "latent_j_per_kg": 500000.0,
                    "boiling_temperature_k": 400.0,
                    "saturation_reference_pa": 101325.0,
                    "vapor_specific_r": 287.0,
                    "relaxation_per_s": 10.0,
                    "chemical_j_per_kg": 3500000.0,
                },
                "full_charge_energy_j": round(2.6 * 3.70 * 3600.0, 2),
            },
            "electrical": {
                "resistance_ohm": 0.045,
                "polarization_resistance_fraction": 0.38,
                "polarization_tau_s": 25.0,
                "reference_temperature_k": 298.15,
                "temperature_log_slope_per_k": -0.026,
                "min_resistance_ohm": 0.005,
                "max_resistance_ohm": 0.5,
                "soc_log_response": [
                    [0.0, 0.50], [0.05, 0.32], [0.1, 0.18], [0.2, 0.06],
                    [0.5, 0.0], [0.8, -0.03], [1.0, 0.02],
                ],
                "initial_soc_fraction": 1.0,
                "nominal_capacity_coulomb": 9360.0,
                "charge_acceptance_fraction": 0.0,
            },
        },
        "shell": make_steel_18650_shell(),
        "vents": make_cyl_vent(0.0088),
    }
    apply_r1r2_params(lco_preset["contents"]["conversion"], lco_p, gas_yield=0.165)
    write_json(BAT_DIR / "lco-18650-2600mah.json", lco_preset)

    # 8. Sync catalog.json
    cat_path = BAT_DIR / "catalog.json"
    cat = json.loads(cat_path.read_text())
    by_id = {m["id"]: m for m in cat["models"]}

    # Update Kokam & Turnigy metadata
    by_id["kokam-slpb533459h4"]["revision"] = "preset-v4-lco-r1r2"
    by_id["kokam-slpb533459h4"]["qualification_summary"] = (
        "Candidate (1-RC + Peltier + R(SOC) + scalable LCO R1/R2): Oxford 40 C 1-RC (0.21 K CUDA RMSE) + "
        "validated Artemis aging + RWTH/NREL LCO-family R1/R2 transfer."
    )
    by_id["turnigy-graphene-5000mah-65c"]["revision"] = "preset-v4-lco-r1r2"
    by_id["turnigy-graphene-5000mah-65c"]["qualification_summary"] = (
        "Candidate (1-RC + Peltier + R(SOC) + scalable LCO R1/R2): Mendeley 25/40 C 1-RC (~0.24 K CUDA RMSE, "
        "5.7-7.7 mV V-RMSE) + RWTH/NREL LCO-family R1/R2 transfer."
    )

    new_entries = [
        {
            "id": "lto-scib-23ah-prismatic",
            "revision": "preset-v1-lto-scib-r1r2-1rc",
            "label": "Toshiba SCiB 23Ah (Prismatic, 23 Ah LTO)",
            "chemistry_family": "LTO (NMC/LTO)",
            "geometry_kind": "prismatic",
            "dimensions_m": [0.020, 0.115, 0.105],
            "nominal_capacity_ah": 23.0,
            "nominal_voltage_v": 2.265,
            "qualification_summary": (
                "Candidate (1-RC + R(SOC) + conservative LTO R1/R2): Hannover SCiB-01/02 1-RC up to 100 A "
                "(16.3 mV SOC>=12% blind holdout) + RWTH LTO-family R1/R2 (mild Tmax~388 C)."
            ),
            "path": "examples/contracts/batteries/lto-scib-23ah-prismatic.json",
        },
        {
            "id": "nmc111-18650-2200mah",
            "revision": "preset-v1-nmc111-r1r2",
            "label": "NMC111 18650 Donor (18650, 2.2 Ah NMC111)",
            "chemistry_family": "NMC111/C",
            "geometry_kind": "cylinder",
            "dimensions_m": [0.0088, 0.0646],
            "nominal_capacity_ah": 2.2,
            "nominal_voltage_v": 3.65,
            "qualification_summary": (
                "Candidate (scalable NMC111 R1/R2 donor): RWTH NMC111 50/50 holdout (n=77 TR, T2~207 C, Tmax~665 C) "
                "+ NREL low-Ni calorimetry; 18650 1-RC electrical scaffold."
            ),
            "path": "examples/contracts/batteries/nmc111-18650-2200mah.json",
        },
        {
            "id": "nmc532-18650-2600mah",
            "revision": "preset-v1-nmc532-r1r2",
            "label": "NMC532 18650 Donor (18650, 2.6 Ah NMC532)",
            "chemistry_family": "NMC532/C",
            "geometry_kind": "cylinder",
            "dimensions_m": [0.0088, 0.0646],
            "nominal_capacity_ah": 2.6,
            "nominal_voltage_v": 3.65,
            "qualification_summary": (
                "Candidate (scalable NMC532 R1/R2 donor): RWTH NMC532 50/50 holdout (n=132 TR, T2~197 C, Tmax~676 vs 679 C) "
                "+ NREL mid-Ni calorimetry; 18650 1-RC electrical scaffold."
            ),
            "path": "examples/contracts/batteries/nmc532-18650-2600mah.json",
        },
        {
            "id": "nmc622-prismatic-50ah",
            "revision": "preset-v1-nmc622-r1r2",
            "label": "NMC622 EV Prismatic Donor (Prismatic, 50 Ah NMC622)",
            "chemistry_family": "NMC622/C",
            "geometry_kind": "prismatic",
            "dimensions_m": [0.026, 0.147, 0.090],
            "nominal_capacity_ah": 50.0,
            "nominal_voltage_v": 3.65,
            "qualification_summary": (
                "Candidate (scalable NMC622 R1/R2 donor): RWTH NMC622 50/50 holdout (T2~188 vs 192 C, Tmax~670 vs 687 C) "
                "+ KIT 4680 NMC cross-format check + Elsner STA; 50 Ah 1-RC scaffold."
            ),
            "path": "examples/contracts/batteries/nmc622-prismatic-50ah.json",
        },
        {
            "id": "lco-18650-2600mah",
            "revision": "preset-v1-lco-r1r2",
            "label": "LCO 18650 Donor (18650, 2.6 Ah LCO)",
            "chemistry_family": "LCO/C",
            "geometry_kind": "cylinder",
            "dimensions_m": [0.0088, 0.0646],
            "nominal_capacity_ah": 2.6,
            "nominal_voltage_v": 3.70,
            "qualification_summary": (
                "Candidate (scalable LCO R1/R2 donor): RWTH LCO 50/50 holdout (n=108 TR, T1~116 C, T2~195 vs 188 C, "
                "Tmax~666 C, 0% SOC benign) + NREL Sanyo 18650-A calorimetry; 18650 1-RC scaffold."
            ),
            "path": "examples/contracts/batteries/lco-18650-2600mah.json",
        },
    ]

    for entry in new_entries:
        if entry["id"] in by_id:
            by_id[entry["id"]].update(entry)
        else:
            cat["models"].append(entry)
            by_id[entry["id"]] = entry

    # Recompute exact sha256 for every model in catalog.json
    for m in cat["models"]:
        p = ROOT / m["path"]
        m["sha256"] = sha256_file(p)

    write_json(cat_path, cat)
    print(f"Updated catalog.json with {len(cat['models'])} models:")
    for m in cat["models"]:
        print(f"  {m['id']:32s} {m['chemistry_family']:20s} {m['revision']:28s} {m['sha256'][:12]}")


if __name__ == "__main__":
    main()
