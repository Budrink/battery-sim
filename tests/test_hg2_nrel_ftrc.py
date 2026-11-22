import hashlib
import json
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class Hg2NrelFtrcTests(unittest.TestCase):
    def test_raw_nrel_bfd_v2_manifest_and_sha256(self) -> None:
        manifest_path = REPO_ROOT / "data/manifests/nrel-battery-failure-databank-v2.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text())
        expected_sha = manifest["files"][0]["sha256"]
        raw_xlsx = REPO_ROOT / "data/experiments/nrel-battery-failure-databank-v2/raw/BatteryFailureDatabankV2.xlsx"
        if raw_xlsx.is_file():
            actual_sha = hashlib.sha256(raw_xlsx.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha)
            self.assertEqual(raw_xlsx.stat().st_size, manifest["files"][0]["size"])

    def test_hg2_ftrc_calibration_and_preset_consistency(self) -> None:
        report = json.loads(
            (REPO_ROOT / "data/model-registry/reports/hg2-nrel-ftrc-20261121.json").read_text()
        )
        ftrc_model = json.loads(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-ftrc-runaway-v1.json").read_text()
        )
        hg2_preset = json.loads(
            (REPO_ROOT / "examples/contracts/batteries/lg-inr18650hg2.json").read_text()
        )

        # Held-out discipline: ESRF18_Oct_Run104 must NOT appear in fit_summary.test_ids.
        fit_ids = set(report["fit_summary"]["test_ids"])
        self.assertEqual(fit_ids, {"ESRF18_Oct_Run103", "ESRF18_Oct_Run105", "ESRF18_Oct_Run106"})
        self.assertEqual(report["check_summary"]["test_ids"], ["ESRF18_Oct_Run104"])
        self.assertNotIn("ESRF18_Oct_Run104", fit_ids)

        # Held-out error on total runaway energy is within +/-5% (actual +1.74%).
        self.assertLess(abs(report["heldout_comparison"]["total_energy_rel_error_pct"]), 5.0)

        # Casing thickness from NREL Cell-Characteristics = 150 um.
        self.assertAlmostEqual(hg2_preset["shell"]["thickness_m"], 0.00015, places=9)
        self.assertEqual(hg2_preset["revision"], "preset-v4")
        self.assertEqual(hg2_preset["provenance"]["status"], "mixed")
        self.assertEqual(ftrc_model["qualification"], "candidate")

        # Standalone FTRC component (`lg-inr18650hg2-ftrc-runaway-v1.json`) matches S-FTRC fit means:
        fp = ftrc_model["parameters"]
        e_r2_ftrc = fp["precursor_yield"] * (fp["mass_kg"] * fp["net_heat_j_per_kg"] + fp["full_charge_energy_j"])
        e_body_ftrc = (1.0 - fp["gas_chemical_fraction"]) * e_r2_ftrc - fp["volatile_initial_mass_kg"] * 500000.0
        e_ejecta_ftrc = fp["gas_chemical_fraction"] * e_r2_ftrc + fp["volatile_initial_mass_kg"] * 3500000.0
        m_gas_ftrc = fp["volatile_initial_mass_kg"] + fp["precursor_yield"] * fp["mass_kg"] * fp["gas_yield"]
        self.assertAlmostEqual(e_body_ftrc / 1000.0, report["fit_summary"]["cell_body_energy_kj_mean"], places=5)
        self.assertAlmostEqual(e_ejecta_ftrc / 1000.0, report["fit_summary"]["ejecta_total_energy_kj_mean"], places=5)
        self.assertAlmostEqual(m_gas_ftrc * 1000.0, report["fit_summary"]["unrecovered_gas_vapor_mass_g_mean"], places=5)

        # Unified lifecycle preset (`preset-v3`) saturates `phi(T >= 400 K) = 1.0` and preserves exact total enthalpy:
        conv = hg2_preset["contents"]["conversion"]
        vp = conv["volatile_phase"]
        e_r2_pool = 1.0 * (conv["mass_kg"] * conv["net_heat_j_per_kg"] + conv["full_charge_energy_j"])
        e_total_net = e_r2_pool - vp["initial_mass_kg"] * vp["latent_j_per_kg"] + vp["initial_mass_kg"] * vp["chemical_j_per_kg"]
        self.assertAlmostEqual(
            e_total_net / 1000.0, report["fit_summary"]["corrected_total_energy_kj_mean"], places=5
        )


if __name__ == "__main__":
    unittest.main()
