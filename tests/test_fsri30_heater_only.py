import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from calibrate_fsri30_heater_only import heater_candidate, warmup_metrics


class HeaterOnlyTests(unittest.TestCase):
    def test_only_two_controller_fields_change(self):
        source = dict(conditions=dict(heating_protocols=[dict(
            proportional_w_per_k=1., feedforward_w=5., maximum_power_w=100.,
            initial_temperature_k=298.15, ramp_k_per_s=.1, cutoff_temperature_k=773.15,
            cutoff_rate_k_per_s=10., sensor_id="B10:case:+x")]),
            battery_models=[dict(chemistry="untouched")],
            assembly=dict(gas_network=dict(valve="untouched")),
            numerics=dict(minimum_dt_s=.005,max_dt_s=.2))
        original=copy.deepcopy(source)
        result=heater_candidate(source,.208,0.)
        self.assertEqual(source,original)
        result["conditions"]["heating_protocols"][0]["proportional_w_per_k"]=1.
        result["conditions"]["heating_protocols"][0]["feedforward_w"]=5.
        self.assertEqual(result,source)

    def test_error_has_no_time_alignment_or_temperature_offset(self):
        experiment=np.array([(0.,25.),(1500.,150.)],
                            dtype=[("time_s",float),("T5_c",float)])
        rows=[dict(time_s=t,shells_c={"B10:case:+x":v+7},
                   batteries={"B10":dict(observed_c=v+7,R2_j=0.)})
              for t,v in [(0.,25.),(750.,87.5),(1500.,150.)]]
        m=warmup_metrics(rows,experiment)
        self.assertAlmostEqual(m["rmse_k"],7.)
        self.assertAlmostEqual(m["bias_k"],7.)
        self.assertAlmostEqual(m["max_abs_k"],7.)

    def test_startup_is_visible_but_not_scored(self):
        experiment=np.array([(0.,25.),(1500.,25.)],
                            dtype=[("time_s",float),("T5_c",float)])
        rows=[dict(time_s=t,shells_c={"B10:case:+x":v},
                   batteries={"B10":dict(observed_c=v,R2_j=0.)})
              for t,v in [(0.,80.),(595.,80.),(600.,25.),(1500.,25.)]]
        m=warmup_metrics(rows,experiment)
        self.assertEqual(m["score_rmse_k"],0.)
        self.assertEqual(m["score_max_abs_k"],0.)
        self.assertEqual(m["max_abs_k"],55.)
        self.assertIsNone(warmup_metrics(rows[:2],experiment)["score_rmse_k"])


if __name__=="__main__":unittest.main()
