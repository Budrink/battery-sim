"""Configuration/calibration guards, not a physical qualification."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from calibrate_fsri30_steel_vent import candidate, metrics, prune


class SteelVentTests(unittest.TestCase):
    def test_preserves_source_routes_and_limits(self):
        source = {
            "battery_models": [{"shell": {
                "conductivity_w_per_m_k": [15,15,15], "material_id": "steel",
                "face_materials": {"+z": {"conductivity_w_per_m_k": [.05]*3, "damage_rate_per_s": .01}}
            }, "contents": {"conversion": {"degradation_rate_per_s": 1e-6}}}],
            "assembly": {"gas_network": {"channels": [{
                "port_id": "B10:case:+z:outer", "from": "local-pore", "to": "cap-neighbor",
                "opening_pressure_pa": 3e6,
                "damage_opening": {"mode": "stochastic_plate", "front_fragment_fraction": .005}
            }]}},
            "conditions": {"heating_protocols": [{}]},
            "numerics": {"simulation": {"minimum_dt_s": .005, "max_dt_s": .2}}
        }
        original = copy.deepcopy(source)
        p = dict(r1_scale=1., radius_m=.001, pressure_pa=100000.,
                 heater_gain=1., heater_feedforward_w=5.)
        out = candidate(source, p)
        self.assertEqual(source, original)
        self.assertEqual(out["numerics"], source["numerics"])
        shell = out["battery_models"][0]["shell"]
        self.assertEqual(shell["thickness_m"], .0002)
        self.assertEqual(shell["face_materials"]["+z"]["conductivity_w_per_m_k"], [15]*3)
        self.assertEqual(shell["face_materials"]["+z"]["damage_rate_per_s"], .01)
        ch = out["assembly"]["gas_network"]["channels"][0]
        self.assertEqual((ch["from"],ch["to"]), ("local-pore","cap-neighbor"))
        self.assertAlmostEqual(ch["damage_opening"]["valve"]["pressure_factor"]*ch["opening_pressure_pa"],100000)
        self.assertEqual(out["conditions"]["heating_protocols"][0]["ramp_k_per_s"], .1)

    def test_peak_height_not_a_pruning_condition(self):
        m = dict(last_s=1800., first_400_s=1760., T5_proxy_c=1200., T5_exp_c=600.,
                 vent_onset_c=130.)
        self.assertIsNone(prune(m,1760.))
        m["first_400_s"] = 1600.
        self.assertEqual(prune(m,1760.), "primary_more_than_100s_early")

    def test_heater_startup_is_not_a_pruning_condition(self):
        m = dict(last_s=400., first_400_s=None, T5_proxy_c=80., T5_exp_c=40.)
        self.assertIsNone(prune(m,1764.))
        m["last_s"] = 700.
        self.assertEqual(prune(m,1764.), "warmup_divergence_30K")

    def test_post1500_heat_and_vent_rejection(self):
        m = dict(last_s=1500., first_400_s=None, T5_proxy_c=180., T5_exp_c=140.,
                 vent_onset_c=130., sustained_temperature_divergence=True)
        self.assertEqual(prune(m,1764.), "post1500_sustained_temperature_divergence")
        m["vent_onset_c"] = 160.
        self.assertEqual(prune(m,1764.), "vent_onset_outside_110_150C")
        m["vent_onset_c"] = None
        self.assertEqual(prune(m,1764.), "no_vent_by_150C")
        m["last_s"] = 1495.
        self.assertIsNone(prune(m,1764.))


if __name__ == "__main__":
    unittest.main()
