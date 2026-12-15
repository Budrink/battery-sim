#!/usr/bin/env python3
"""Install native CyclicAgingLaw, charge_degradation_per_nominal_charge, product_conductivity_ratio,
and internal_short across all live catalog presets and sync catalog.json SHA256 hashes.

Honest provenance is recorded inside every preset's `cyclic_aging.source` field.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "examples/contracts/batteries"
DEMO_PACK = ROOT / "examples/contracts/demos/pack-15s1p-lfp-314ah-immersion.json"

R_GAS = 8.314462618

# Experimentally calibrated degradation mechanism parameters (see data/model-registry/degradation-mechanisms-calibration.json):
# - Cold Li-plating on graphite anode: KIT LG HG2 (228 cells, 0/10/25/40 C x 0.33-1.67C; median rel err 18.4%)
# - Ohmic/electrolyte knee share: KIT LG HG2 PLSV R_10ms vs R_1s (140 cyclic cells: 61.9% at 25 C)
# - LFP knee resistance multiplier: Kollmeyer A123 OCV & R (pre-knee ~0.15 vs knee 0.72 dR/dSOH -> ~3.8x)
# - Baseline LAM vs LLI share: Oxford Kokam 8-cell C/18 OCV DVA (mean 13.5% +/- 7.3%)
CALIBRATED_GRAPHITE_MECHANISMS = {
    "cold_plating_temp_k": 288.98,
    "cold_plating_rate_per_c": 0.552,
    "cold_plating_activation_j_per_mol": 52068.0,
    "lam_base_fraction": 0.135,
    "electrolyte_base_fraction": 0.08,
    "electrolyte_activation_j_per_mol": 58000.0,
    "knee_electrolyte_fraction": 0.619,
    "plating_short_hazard_gain": 4.0,
    "electrolyte_r_growth_multiplier": 2.2,
}

# Exact Wang et al. (2011) J. Power Sources 196:3942 A123 ANR26650M1 (B=31630, Ea=31500 J/mol, z=0.55, Q=2.2Ah)
LFP_WANG_A_SEI = round(31630.0 * math.exp(-31500.0 / (R_GAS * 298.15)) * (2.2 ** 0.55) / 100.0, 6)

# Exact Samsung 30T validated CC aging (Duque et al., Borealis UYPYDJ v2: a=0.19639254, p=1.1287534 at 25C, 2.8C)
S30T_A_SEI = round(0.19639254112523782 / (1000.0 ** 1.128753358981388), 8)

# Exact Panasonic NCR18650B L03 validated (Galijatovic et al., Zenodo 7896429: a=0.079241385, p=0.58926686 at 40C)
PANA_L03_A_SEI = round(0.07924138498566441 / (1000.0 ** 0.5892668552548825), 7)

AGING_LAWS = {
    "a123-anr26650m1-b": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": LFP_WANG_A_SEI,
            "sei_exponent": 0.55,
            "knee_cycles": 11000.0,
            "knee_exponent": 3.4092,
            "activation_energy_j_per_mol": 31500.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 0.5,
            "c_rate_exponent": 0.08,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 0.85,
            "cold_plating_activation_j_per_mol": 32000.0,
            "source": "calibrated: Wang 2011 A123 LFP (15-60C) + Kollmeyer A123 OCV&R knee (R_elec=3.8x) + KIT HG2 228c cold-plating & R_10ms (61.9%) + Oxford DVA LAM (13.5% transfer)",
        },
        "eps_chg": 1.6e-4,
        "prod_cond": 0.25,
    },
    "samsung-inr21700-30t": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": S30T_A_SEI,
            "sei_exponent": 1.128753,
            "knee_cycles": 3200.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 28000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 2.8,
            "c_rate_exponent": 0.25,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "validated: samsung-inr21700-30t-cc-aging-validated-v1 (Duque et al., 25 C 2.8C, blind RMSE 2.04%); Ea/cold family prior",
        },
        "eps_chg": 2.5e-4,
        "prod_cond": 0.15,
    },
    "panasonic-ncr18650b": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": PANA_L03_A_SEI,
            "sei_exponent": 0.589267,
            "knee_cycles": 4500.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 28500.0,
            "reference_temperature_k": 313.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.20,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "validated: panasonic-ncr18650b-l03-aging-validated-v1 (Galijatovic et al., 40 C); multi-T Ea from Zenodo 7896429",
        },
        "eps_chg": 3.2e-4,
        "prod_cond": 0.15,
    },
    "kokam-slpb533459h4": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00124,
            "sei_exponent": 0.61,
            "knee_cycles": 9500.0,
            "knee_exponent": 3.5,
            "activation_energy_j_per_mol": 29000.0,
            "reference_temperature_k": 313.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.15,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.1,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "validated: kokam-slpb533459h4-aging-validated-v1 (Oxford 40 C Artemis, blind Cell4/Cell8 RMSE 1.74-1.95%)",
        },
        "eps_chg": 2.0e-4,
        "prod_cond": 0.18,
    },
    "lg-inr18650hg2": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00215,
            "sei_exponent": 0.62,
            "knee_cycles": 2400.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 30000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.22,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.25,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "calibrated: KIT HG2 lifetime charge_degradation (8.88e-4/Qnom) + NMC811/SiOx-C aging envelope",
        },
        "eps_chg": None,  # preserve existing calibrated 8.87841e-4
        "prod_cond": None,  # preserve existing 0.05
    },
    "kwak-inr21700-50e": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00185,
            "sei_exponent": 0.60,
            "knee_cycles": 2800.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 29000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.20,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "family-prior: NCA/Si-C (Samsung 30T / Panasonic NCA transfer)",
        },
        "eps_chg": None,  # preserve existing 8.87841e-4
        "prod_cond": 0.15,
    },
    "panasonic-ncr18650pf": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": PANA_L03_A_SEI,
            "sei_exponent": 0.589267,
            "knee_cycles": 4000.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 28500.0,
            "reference_temperature_k": 313.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.20,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "family-prior: NCA transfer from validated panasonic-ncr18650b-l03",
        },
        "eps_chg": 3.0e-4,
        "prod_cond": 0.15,
    },
    "lg-e66": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00195,
            "sei_exponent": 0.60,
            "knee_cycles": 2800.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 30000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.18,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "family-prior: EV NMC pouch transfer from LG HG2 / Samsung 30T",
        },
        "eps_chg": 2.8e-4,
        "prod_cond": 0.15,
    },
    "nmc622-prismatic-50ah": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00175,
            "sei_exponent": 0.58,
            "knee_cycles": 3400.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 29500.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.16,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.1,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "family-prior: NMC622/C EV prismatic prior",
        },
        "eps_chg": 2.4e-4,
        "prod_cond": 0.18,
    },
    "nmc532-18650-2600mah": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00165,
            "sei_exponent": 0.58,
            "knee_cycles": 3800.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 29500.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.15,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.1,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "family-prior: NMC532/C prior",
        },
        "eps_chg": 2.2e-4,
        "prod_cond": 0.18,
    },
    "nmc111-18650-2200mah": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00150,
            "sei_exponent": 0.57,
            "knee_cycles": 4400.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 29000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.14,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.0,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "family-prior: NMC111/C prior",
        },
        "eps_chg": 2.0e-4,
        "prod_cond": 0.20,
    },
    "lco-18650-2600mah": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00220,
            "sei_exponent": 0.62,
            "knee_cycles": 2200.0,
            "knee_exponent": 3.2,
            "activation_energy_j_per_mol": 29500.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.20,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "family-prior: LCO/C transfer from validated Kokam Oxford",
        },
        "eps_chg": 3.0e-4,
        "prod_cond": 0.15,
    },
    "turnigy-graphene-5000mah-65c": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00205,
            "sei_exponent": 0.62,
            "knee_cycles": 2400.0,
            "knee_exponent": 3.2,
            "activation_energy_j_per_mol": 29500.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.18,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.1,
            "cold_plating_activation_j_per_mol": 34000.0,
            "source": "family-prior: LCO-NMC pouch transfer from validated Kokam Oxford",
        },
        "eps_chg": 2.8e-4,
        "prod_cond": 0.18,
    },
    "lto-scib-23ah-prismatic": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00058,
            "sei_exponent": 0.55,
            "knee_cycles": 35000.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 24000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 2.0,
            "c_rate_exponent": 0.06,
            "cold_plating_temp_k": 253.15,
            "cold_plating_rate_per_c": 0.0,
            "cold_plating_activation_j_per_mol": 0.0,
            "source": "family-prior: LTO (Toshiba SCiB >15000 FEC class, zero graphite lithium plating)",
        },
        "eps_chg": 3.5e-5,
        "prod_cond": 0.40,
    },
    "na-ion-3200mah-26700": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": 0.00180,
            "sei_exponent": 0.56,
            "knee_cycles": 6500.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 28000.0,
            "reference_temperature_k": 298.15,
            "reference_c_rate": 0.5,
            "c_rate_exponent": 0.10,
            "cold_plating_temp_k": 273.15,
            "cold_plating_rate_per_c": 0.35,
            "cold_plating_activation_j_per_mol": 28000.0,
            "source": "family-prior: Na-ion NFM/Hard-C (~3000 FEC class, reduced cold plating)",
        },
        "eps_chg": 2.0e-4,
        "prod_cond": 0.22,
    },
    "fsri30-18650-selfheat059": {
        "cyclic_aging": {
            "enabled": True,
            "sei_prefactor": PANA_L03_A_SEI,
            "sei_exponent": 0.589267,
            "knee_cycles": 4000.0,
            "knee_exponent": 3.0,
            "activation_energy_j_per_mol": 28500.0,
            "reference_temperature_k": 313.15,
            "reference_c_rate": 1.0,
            "c_rate_exponent": 0.20,
            "cold_plating_temp_k": 283.15,
            "cold_plating_rate_per_c": 1.2,
            "cold_plating_activation_j_per_mol": 35000.0,
            "source": "family-prior: 18650 NCA transfer from validated panasonic-ncr18650b-l03",
        },
        "eps_chg": 3.0e-4,
        "prod_cond": 0.15,
    },
}

# Only presets explicitly calibrated with internal_short (e.g. fsri30-18650-selfheat059) retain it;
# never inject uncalibrated internal_short into ARC/R1/R2 presets where full_charge_energy_j is
# already partitioned with R2 chemistry.
PRESETS_WITH_CALIBRATED_ISC = {"fsri30-18650-selfheat059"}


def main():
    catalog_path = CATALOG_DIR / "catalog.json"
    catalog = json.loads(catalog_path.read_text())

    for preset_path in sorted(CATALOG_DIR.glob("*.json")):
        if preset_path.name == "catalog.json":
            continue
        model = json.loads(preset_path.read_text())
        mid = model["id"]
        spec = AGING_LAWS.get(mid)
        if spec is None:
            print(f"WARN: no aging spec for {mid}")
            continue
        conv = model["contents"]["conversion"]
        elec = model["contents"]["electrical"]
        ca = dict(spec["cyclic_aging"])
        # Inject experimentally calibrated mechanism decomposition (preserve LTO zero-plating physics)
        is_lto = "lto" in mid
        for mk, mv in CALIBRATED_GRAPHITE_MECHANISMS.items():
            if is_lto and mk.startswith("cold_plating"):
                continue
            ca[mk] = mv
        if "a123" in mid or "lfp" in mid:
            ca["electrolyte_r_growth_multiplier"] = 3.8  # Kollmeyer A123 OCV & R pre-knee vs knee fit
        conv["cyclic_aging"] = ca
        if spec["eps_chg"] is not None:
            conv["charge_degradation_per_nominal_charge"] = spec["eps_chg"]
        if spec["prod_cond"] is not None and "product_conductivity_ratio" not in elec:
            elec["product_conductivity_ratio"] = spec["prod_cond"]
        if mid not in PRESETS_WITH_CALIBRATED_ISC and "internal_short" in conv:
            del conv["internal_short"]

        encoded = (json.dumps(model, indent=2) + "\n").encode("utf-8")
        preset_path.write_bytes(encoded)
        sha = hashlib.sha256(encoded).hexdigest()
        for row in catalog["models"]:
            if row["id"] == mid:
                row["sha256"] = sha
        print(f"Updated {preset_path.name:36s} sha256={sha[:12]}...")

    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")

    # Sync demo 15S1P LFP 314Ah pack with exact calibrated A123 LFP cyclic_aging law + mechanisms
    if DEMO_PACK.exists():
        demo = json.loads(DEMO_PACK.read_text())
        lfp_ca = dict(AGING_LAWS["a123-anr26650m1-b"]["cyclic_aging"])
        for mk, mv in CALIBRATED_GRAPHITE_MECHANISMS.items():
            lfp_ca[mk] = mv
        lfp_ca["electrolyte_r_growth_multiplier"] = 3.8
        for bm in demo.get("battery_models", []):
            bm["contents"]["conversion"]["cyclic_aging"] = lfp_ca
            bm["contents"]["conversion"]["charge_degradation_per_nominal_charge"] = 1.6e-4
            bm["contents"]["electrical"]["product_conductivity_ratio"] = 0.25
        DEMO_PACK.write_text(json.dumps(demo, indent=2) + "\n")
        print(f"Synced {DEMO_PACK.relative_to(ROOT)} with native A123 LFP cyclic_aging law.")


if __name__ == "__main__":
    main()
