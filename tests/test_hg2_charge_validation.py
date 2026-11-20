import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.battery_models.frozen_charge_validation import prepare,predict


class HG2ChargeValidationTests(unittest.TestCase):
    def test_right_hold_charge_and_rc_ignore_measured_soc_or_voltage(self):
        model=dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.01,.01],r1_ohm=.02,
                   polarization_capacitance_f=500.,c20_discharge_capacity_ah=3.,current_interpolation='right_hold')
        trace=dict(time=np.array([0.,10.]),current=np.array([0.,3.]),voltage=np.array([0.,0.]),ah=np.array([0.,0.]))
        soc,rc,v,q=predict(model,trace,.2,0.)
        self.assertAlmostEqual(q[-1],30/3600)
        self.assertAlmostEqual(soc[-1],.2+10/3600)
        self.assertAlmostEqual(rc['voltage_v'][-1],.06*(1-np.exp(-1)))
        self.assertLess(abs(rc['residual_j']).max(),1e-12)
        altered=dict(trace,voltage=np.array([100.,100.]),ah=np.array([-100.,100.]))
        np.testing.assert_array_equal(v,predict(model,altered,.2,0.)[2])

    def test_already_opened_charge_rejected_before_raw_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);policy=root/'policy.json';profile=root/'profile.json'
            charge='raw/25degC/date_Charge14.mat';previous='raw/25degC/date_Mixed7_test.mat'
            policy.write_text(json.dumps(dict(files=[dict(path=charge,role='final_validation',previously_scored=False),
                                                       dict(path=previous,role='development_check')])))
            profile.write_text(json.dumps(dict(model_id='lg-inr18650hg2',parameters=dict(source=str(root/'not-existing-source'),split_policy=dict(path=str(policy))))))
            (root/'prior.access.json').write_text(json.dumps(dict(files=[charge])))
            with self.assertRaisesRegex(ValueError,'already exposed'):
                prepare(profile,root,root/'output',[14])
            self.assertFalse((root/'output').exists())


if __name__=='__main__':unittest.main()
