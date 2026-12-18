"""Tests for ready-to-use battery catalog exporter (`scripts/export_battery_presets.py`)."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
except ImportError:
    Draft202012Validator = None


ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "examples/contracts/batteries"
SCHEMA_PATH = ROOT / "schemas/battery-v1.schema.json"


class BatteryCatalogTests(unittest.TestCase):
    def test_exporter_produces_valid_battery_v1_contracts(self):
        schema = json.loads(SCHEMA_PATH.read_text())
        validator = None
        if Draft202012Validator is not None:
            registry = Registry().with_resource(schema["$id"], Resource.from_contents(schema))
            validator = Draft202012Validator(schema, registry=registry)

        catalog = json.loads((CATALOG_DIR / "catalog.json").read_text())
        self.assertEqual(catalog["format"], "battery-sim.battery-catalog")
        self.assertEqual(catalog["version"], 1)
        self.assertGreaterEqual(len(catalog["models"]), 9)

        expected = {
            "lg-inr18650hg2",
            "panasonic-ncr18650b",
            "panasonic-ncr18650pf",
            "samsung-inr21700-30t",
            "a123-anr26650m1-b",
            "kokam-slpb533459h4",
            "turnigy-graphene-5000mah-65c",
            "lg-e66",
            "kwak-inr21700-50e",
            "na-ion-3200mah-26700",
            "lto-scib-23ah-prismatic",
            "nmc111-18650-2200mah",
            "nmc532-18650-2600mah",
            "nmc622-prismatic-50ah",
            "lco-18650-2600mah",
            "morrow-104ah-prismatic-lfp",
            "tempest-280ah-prismatic-lfp",
            "calb-60ah-prismatic-nmc",
        }
        ids = {row["id"] for row in catalog["models"]}
        self.assertTrue(expected.issubset(ids))

        required_top = {"format", "version", "id", "revision", "provenance", "geometry", "contents", "shell", "vents"}
        for row in catalog["models"]:
            model_path = ROOT / row["path"]
            self.assertTrue(model_path.exists(), f"Missing preset file {model_path}")
            raw_bytes = model_path.read_bytes()
            self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(), row["sha256"], f"SHA256 mismatch for {row['id']}")
            model = json.loads(raw_bytes)
            if validator is not None:
                validator.validate(model)
            self.assertEqual(set(model.keys()), required_top)
            self.assertEqual(model["format"], "battery-sim.battery")
            self.assertEqual(model["version"], 1)
            self.assertEqual(model["id"], row["id"])
            self.assertEqual(model["revision"], row["revision"])
            self.assertIn(model["provenance"]["status"], ("mixed", "calibrated"))
            self.assertTrue(model["provenance"]["notes"])
            self.assertIn(model["geometry"]["kind"], ("cylinder", "prismatic", "pouch"))
            dims = model["geometry"]["dimensions_m"]
            vol = math.pi * dims[0] ** 2 * dims[1] if model["geometry"]["kind"] == "cylinder" else math.prod(dims)

            # Positive inert heat capacity & positive pore headroom invariants
            conv = model["contents"]["conversion"]
            liq_cap = conv["volatile_phase"]["initial_mass_kg"] * conv["volatile_phase"]["liquid_cp"]
            solid_cap = conv["mass_kg"] * conv["reactant_cp"]
            self.assertGreater(
                model["contents"]["thermal"]["heat_capacity_j_per_k"],
                solid_cap + liq_cap,
                f"Inert heat capacity not positive for {row['id']}",
            )
            occupied = conv["mass_kg"] / 2300.0 + conv["volatile_phase"]["initial_mass_kg"] / 1200.0
            self.assertLess(occupied, vol, f"No free pore volume left for {row['id']}")

            elec = model["contents"]["electrical"]
            if row["id"] == "fsri30-18650-selfheat059":
                self.assertEqual(model["revision"].removesuffix("-stochastic-v1"), "preset-v1")
            elif row["id"] == "lg-inr18650hg2":
                self.assertEqual(model["revision"].removesuffix("-stochastic-v1"), "preset-v6")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("entropic_soc_response", elec)
                self.assertEqual(len(elec["entropic_soc_response"]), 5)
            elif row["id"] == "panasonic-ncr18650b":
                self.assertEqual(model["revision"].removesuffix("-stochastic-v1"), "preset-v4")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("entropic_soc_response", elec)
                self.assertIn("soc_log_response", elec)
            elif row["id"] == "a123-anr26650m1-b":
                self.assertEqual(model["revision"], "preset-v4-lfp-r1r2-uccs-temp")
                self.assertEqual(model["provenance"]["status"], "calibrated")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
                self.assertIn("entropic_soc_response", elec)
            elif row["id"] == "na-ion-3200mah-26700":
                self.assertEqual(model["revision"], "preset-v1-naion-r1r2-1rc")
                self.assertEqual(model["provenance"]["status"], "calibrated")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
            elif row["id"] in ("panasonic-ncr18650pf", "samsung-inr21700-30t"):
                self.assertEqual(model["revision"], "preset-v4-nca-r1r2")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
                self.assertIn("entropic_soc_response", elec)
            elif row["id"] == "lg-e66":
                self.assertEqual(model["revision"], "preset-v4-nmc811-r1r2")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
            elif row["id"] in ("kokam-slpb533459h4", "turnigy-graphene-5000mah-65c"):
                self.assertEqual(model["revision"], "preset-v4-lco-r1r2")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
                self.assertIn("entropic_soc_response", elec)
            elif row["id"] == "lto-scib-23ah-prismatic":
                self.assertEqual(model["revision"], "preset-v1-lto-scib-r1r2-1rc")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
            elif row["id"] in (
                "nmc111-18650-2200mah",
                "nmc532-18650-2600mah",
                "nmc622-prismatic-50ah",
                "lco-18650-2600mah",
            ):
                self.assertTrue(model["revision"].startswith("preset-v1-"))
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
            elif row["id"] in (
                "morrow-104ah-prismatic-lfp",
                "tempest-280ah-prismatic-lfp",
                "calb-60ah-prismatic-nmc",
                "molicel-inr21700-p45b",
                "ev-4680-nmc811-23ah",
                "ev-4680-lfp-15ah",
            ):
                self.assertTrue(model["revision"].startswith("preset-v1-"))
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertIn("soc_log_response", elec)
                ca = conv["cyclic_aging"]
                self.assertTrue(ca.get("enabled", False))
                self.assertGreater(ca.get("calendar_prefactor", 0.0), 0.0)
                if row["id"] == "tempest-280ah-prismatic-lfp":
                    self.assertEqual(len(elec.get("entropic_soc_response", [])), 5)
                if row["id"] == "calb-60ah-prismatic-nmc":
                    self.assertGreater(ca.get("cold_plating_rate_per_c", 0.0), 1.0)
            elif row["id"] == "kwak-inr21700-50e":
                self.assertEqual(model["revision"].removesuffix("-stochastic-v1"), "preset-v1-r9")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertGreater(elec["polarization_resistance_fraction"], 0.0)
                self.assertLess(elec["polarization_resistance_fraction"], 1.0)
                self.assertGreater(elec["polarization_tau_s"], 0.0)
            else:
                self.assertEqual(model["revision"].removesuffix("-stochastic-v1"), "preset-v3")
                self.assertIn("polarization_resistance_fraction", elec)
                self.assertIn("polarization_tau_s", elec)
                self.assertGreater(elec["polarization_resistance_fraction"], 0.0)
                self.assertLess(elec["polarization_resistance_fraction"], 1.0)
                self.assertGreater(elec["polarization_tau_s"], 0.0)
                self.assertIn("soc_log_response", elec)
                self.assertGreaterEqual(len(elec["soc_log_response"]), 2)
                if row["id"] != "lg-e66":
                    self.assertIn("entropic_soc_response", elec)

    def test_exporter_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(ROOT / "scripts/export_battery_presets.py"), "--output-dir", tmp], check=True)
            first = {p.name: p.read_bytes() for p in sorted(Path(tmp).glob("*.json"))}
            subprocess.run([sys.executable, str(ROOT / "scripts/export_battery_presets.py"), "--output-dir", tmp], check=True)
            second = {p.name: p.read_bytes() for p in sorted(Path(tmp).glob("*.json"))}
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
