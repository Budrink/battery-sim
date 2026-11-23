import hashlib
import json
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class Hg2UnifiedLifecycleTests(unittest.TestCase):
    def test_arc_benchmark_manifest_and_sha256(self) -> None:
        manifest = json.loads(
            (REPO_ROOT / "data/manifests/hg2-ifpen-ineris-arc-2019.json").read_text()
        )
        raw_path = REPO_ROOT / "data/experiments/hg2-ifpen-ineris-arc-2019" / manifest["files"][0]["path"]
        if raw_path.is_file():
            self.assertEqual(hashlib.sha256(raw_path.read_bytes()).hexdigest(), manifest["files"][0]["sha256"])

    def test_unified_preset_v6_covers_all_four_regimes_rc_and_peltier(self) -> None:
        self.assertTrue(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v1.json").is_file(),
            "Prior v1 lifecycle component must remain preserved",
        )
        self.assertTrue(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v2.json").is_file(),
            "Prior v2 lifecycle component must remain preserved",
        )
        self.assertTrue(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v3.json").is_file(),
            "Prior v3 lifecycle component must remain preserved",
        )
        self.assertTrue(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json").is_file(),
            "Runaway chemistry layer must exist",
        )
        self.assertTrue(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-runaway-fixture-arc-ftrc-v1.json").is_file(),
            "Runaway fixture layer must exist",
        )
        hg2 = json.loads((REPO_ROOT / "examples/contracts/batteries/lg-inr18650hg2.json").read_text())
        unified = json.loads(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-unified-lifecycle-v4.json").read_text()
        )
        chemistry = json.loads(
            (REPO_ROOT / "examples/battery-models/lg-inr18650hg2-runaway-chemistry-v1.json").read_text()
        )
        ftrc_report = json.loads(
            (REPO_ROOT / "data/model-registry/reports/hg2-nrel-ftrc-20261121.json").read_text()
        )

        self.assertEqual(hg2["revision"], "preset-v6")
        self.assertEqual(hg2["provenance"]["status"], "mixed")
        self.assertAlmostEqual(hg2["shell"]["thickness_m"], 0.00015, places=9)
        self.assertTrue(chemistry["all_gates_pass"])
        self.assertTrue(unified["verification_summary"]["runaway_chemistry_all_gates_pass"])

        # 1. Working electrical, 1-RC relaxation, Peltier entropy & multi-temperature table (-20..+60 C)
        elec = hg2["contents"]["electrical"]
        self.assertEqual(len(elec["entropic_soc_response"]), 5)
        self.assertEqual(elec["initial_soc_fraction"], 1.0)
        self.assertAlmostEqual(elec["resistance_ohm"], 0.0460467, places=6)
        self.assertAlmostEqual(
            elec["resistance_ohm"] * (1.0 - elec["polarization_resistance_fraction"]),
            0.0201868,
            places=6,
        )
        self.assertAlmostEqual(elec["polarization_tau_s"], 60.0, places=6)
        rc_check = unified["verification_summary"]["rc_pulse_relaxation_25c"]
        self.assertLess(rc_check["pulse_10a_10s_active_heat_j"], 0.5 * rc_check["pulse_10a_10s_legacy_dc_heat_j"])
        self.assertEqual(len(elec["temperature_log_response"]), 7)
        self.assertEqual(elec["temperature_log_response"][4], [298.15, 0.0])
        self.assertEqual(elec["nominal_capacity_coulomb"], 10800.0)
        self.assertEqual(elec["charge_acceptance_fraction"], 1.0)
        self.assertAlmostEqual(elec["product_conductivity_ratio"], 0.05, places=6)

        # 2. Cycling & calendar aging
        conv = hg2["contents"]["conversion"]
        self.assertGreater(conv["charge_degradation_per_nominal_charge"], 5e-4)
        self.assertLess(conv["charge_degradation_per_nominal_charge"], 2e-3)
        self.assertLess(unified["verification_summary"]["arc_100soc_fit"]["cal_1yr_pct"], 2.0)

        # 3. HWS-ARC onset, venting & explosion milestones (100% SOC + 50% SOC shift)
        arc100 = unified["verification_summary"]["arc_100soc_fit"]
        arc50 = unified["verification_summary"]["arc_50soc_heldout_check"]
        self.assertAlmostEqual(arc100["dur_stage3_min"], 267.0, delta=6.0)
        self.assertAlmostEqual(arc100["T_vent_c"], 165.0, delta=4.0)
        self.assertAlmostEqual(arc100["T_at_48c_min"], 190.0, delta=5.0)
        self.assertAlmostEqual(arc100["stage4_s"], 28.5, delta=5.0)
        self.assertAlmostEqual(arc100["T_max_c"], 615.0, delta=25.0)
        self.assertGreater(arc50["dur_stage3_min"], arc100["dur_stage3_min"])
        self.assertGreater(arc50["T_at_48c_min"], arc100["T_at_48c_min"])

        # 4. NREL BFD v2 total runaway+combustion enthalpy & mixed-pack volatile compatibility
        self.assertEqual(conv["volatile_phase"]["chemical_j_per_kg"], 3500000.0)
        ledger = unified["verification_summary"]["energy_ledger_100soc"]
        self.assertAlmostEqual(
            ledger["total_net_runaway_plus_combustion_kj"],
            ftrc_report["fit_summary"]["corrected_total_energy_kj_mean"],
            places=5,
        )
        self.assertLess(abs(ledger["nrel_sftrc_heldout_rel_error_pct"]), 5.0)


if __name__ == "__main__":
    unittest.main()
