import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from panasonic_fsri_consistency import audit, prepare_fixture, require_frozen_cell


class PanasonicFsriConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonical = json.loads((ROOT / "examples/contracts/batteries/panasonic-ncr18650b.json").read_text())
        cls.hybrid = json.loads((ROOT / "examples/contracts/fsri30-ncr18650b-unified-v1.json").read_text())

    def test_same_id_and_revision_do_not_hide_different_cell_laws(self):
        aliased = copy.deepcopy(self.hybrid)
        aliased["battery_models"][0]["revision"] = self.canonical["revision"]
        for battery in aliased["assembly"]["batteries"]:
            battery["model_revision"] = self.canonical["revision"]
        report = audit(aliased, self.canonical)
        self.assertTrue(report["models"][0]["same_catalog_identity"])
        self.assertFalse(report["cell_laws_match"])
        paths = {d["path"] for d in report["models"][0]["cell_law_differences"]}
        self.assertIn("/contents/thermal/heat_capacity_j_per_k", paths)
        self.assertIn("/contents/conversion/internal_short", paths)

    def test_preparation_preserves_fixture_and_invalidates_old_qualification(self):
        before = copy.deepcopy(self.hybrid)
        prepared = prepare_fixture(self.hybrid, self.canonical, "retained-fixture.json")
        self.assertEqual(self.hybrid, before)
        old_net, new_net = before["assembly"]["gas_network"], prepared["assembly"]["gas_network"]
        self.assertEqual(old_net["compartments"], new_net["compartments"])
        self.assertEqual(old_net["thermal_contacts"], new_net["thermal_contacts"])
        for old, new in zip(old_net["channels"], new_net["channels"]):
            if old["kind"] != "rupture":
                self.assertEqual(old, new)
            else:
                for key in ("area_m2", "from", "to", "port_id", "shell_thermal_volume"):
                    self.assertEqual(old[key], new[key])
                self.assertEqual(new["opening_pressure_pa"], self.canonical["vents"][0]["channel"]["opening_pressure_pa"])
        self.assertEqual(prepared["conditions"], before["conditions"])
        self.assertEqual(prepared["numerics"], before["numerics"])
        self.assertEqual(prepared["battery_models"][0]["geometry"], before["battery_models"][0]["geometry"])
        self.assertNotEqual(prepared["battery_models"][0]["revision"], self.canonical["revision"])
        self.assertFalse(prepared["metadata"]["calibrated"])
        self.assertTrue(require_frozen_cell(prepared, self.canonical)["cell_laws_match"])

    def test_fixture_edits_allowed_but_all_cell_law_edits_rejected(self):
        prepared = prepare_fixture(self.hybrid, self.canonical, "retained-fixture.json")
        prepared["conditions"]["heating_protocols"][0]["maximum_power_w"] *= 1.1
        require_frozen_cell(prepared, self.canonical)
        for section in ("conversion", "thermal", "electrical"):
            changed = copy.deepcopy(prepared)
            changed["battery_models"][0]["contents"][section]["unexpected_override"] = 1
            with self.assertRaisesRegex(ValueError, "changes canonical"):
                require_frozen_cell(changed, self.canonical)
        updated_catalog = copy.deepcopy(self.canonical)
        updated_catalog["shell"]["contents_contact_h"] *= 1.01
        with self.assertRaises(ValueError):
            require_frozen_cell(prepared, updated_catalog)

    def test_explicit_vent_override_and_missing_route_are_rejected(self):
        prepared = prepare_fixture(self.hybrid, self.canonical, "retained-fixture.json")
        channel = next(ch for ch in prepared["assembly"]["gas_network"]["channels"] if ch["kind"] == "rupture")
        channel["damage_opening"]["valve"]["radius_m"] *= 2
        with self.assertRaisesRegex(ValueError, "vent laws"):
            require_frozen_cell(prepared, self.canonical)
        prepared = prepare_fixture(self.hybrid, self.canonical, "retained-fixture.json")
        prepared["assembly"]["gas_network"]["channels"] = [ch for ch in prepared["assembly"]["gas_network"]["channels"]
            if not (ch.get("kind") == "rupture" and ch.get("port_id", "").startswith("B10:"))]
        with self.assertRaisesRegex(ValueError, "vent laws"):
            require_frozen_cell(prepared, self.canonical)


if __name__ == "__main__":
    unittest.main()
