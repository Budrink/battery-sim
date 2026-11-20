import unittest
import json
from pathlib import Path
import tempfile

import numpy as np

from scripts.battery_models.frozen_turnigy_validation import simulate, execute, select_files, SOURCES
from scripts.battery_models.frozen_aging_validation import content_hash
from scripts.battery_models.sources import digest


class TurnigyValidationTests(unittest.TestCase):
    def test_temperature_spectrum_uses_integrated_current_and_adds_energy(self):
        model=dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.01,.01],c20_discharge_capacity_ah=3.,
            temperature_reference_c=0.,r0_alpha_per_k=.05,instantaneous_current_scale_a=2.,
            temperature_rc_branches=[dict(r1_soc=[0.,1.],r1_ohm_by_soc=[r,r],
                r1_alpha_per_k=.03,capacitance_f=c) for r,c in ((.02,500.),(.03,2000.))])
        t=np.array([0.,0.,1.,10.,100.]);i=np.full(len(t),-2.);q=-2*t/3600
        expected=4+q/3+2*np.arcsinh(i/2)*.01
        for r,c in ((.02,500.),(.03,2000.)):
            expected+=-2*r+(r*.05+2*r)*np.exp(-t/(r*c))
        trace=dict(time=t,current=i,voltage=expected,ah=np.zeros(len(t)),temperature_c=np.zeros(len(t)))
        metrics,v,soc,rc=simulate(model,trace,.05)
        np.testing.assert_allclose(v,expected,atol=1e-14)
        np.testing.assert_allclose(soc,1+q/3,atol=1e-14)
        self.assertAlmostEqual(metrics['rc_work_j'],metrics['rc_heat_j']+metrics['rc_storage_change_j'],places=10)
        self.assertGreater(metrics['fast_drop_heat_j'],0.)

    def test_pf_selects_standalone_protocols_not_composite_aliases(self):
        names=['raw/Panasonic 18650PF Data/25degC/Drive cycles/date 25degC_LA92_Pan18650PF.mat',
               'raw/Panasonic 18650PF Data/10degC/Drive Cycles/date 10degC_LA92_Pan18650PF.mat',
               'raw/Panasonic 18650PF Data/10degC/Drive Cycles/date 10degC_US06_HWFET_UDDS_LA92_NN_Pan18650PF.mat',
               'raw/Panasonic 18650PF Data/0degC/Drive cycles/date 0degC_LA92_Pan18650PF.mat']
        policy=dict(files=[dict(path=n,role='final_validation') for n in names])
        chosen=select_files(policy,SOURCES['panasonic-ncr18650pf'])
        self.assertEqual([r['path'] for r in chosen],names[:2])
        self.assertEqual([r['temperature_group'] for r in chosen],['25degC','10degC'])

    def test_changed_profile_rejected_before_source_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);profile=root/'profile.json';profile.write_text('{}')
            policy=root/'policy.json';policy.write_text('{}')
            readme=root/'readme.txt';readme.write_text('boundary')
            plan=dict(profile_path=str(profile),profile_sha256=digest(profile),
                policy_path=str(policy),policy_sha256=digest(policy),readme=str(readme),
                readme_sha256=digest(readme),source=str(root),files=[],code={},output=str(root/'out'))
            path=root/(content_hash(plan)+'.json');path.write_text(json.dumps(plan))
            profile.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'Frozen profile changed'):
                execute(path)
            self.assertFalse((root/'out').exists())
            self.assertFalse(path.with_suffix('.access.json').exists())

    def test_counter_resets_do_not_reset_free_soc_or_voltage(self):
        model = dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.01,.01],r1_ohm=.02,
                     polarization_capacitance_f=500.,c20_discharge_capacity_ah=5.)
        t = np.array([0.,10.,100.,300.]); i = np.full(4,-5.)
        q = -5*t/3600
        expected_rc = -.1 + (.0001+.1)*np.exp(-t/10)
        v = 4+q/5-.05+expected_rc
        trace = dict(time=t,current=i,voltage=v,ah=q)
        metrics,predicted,soc,rc = simulate(model,trace)
        np.testing.assert_allclose(predicted,v,atol=1e-14)
        np.testing.assert_allclose(soc,1+q/5,atol=1e-14)
        self.assertLess(metrics['rc_residual_j'],1e-10)
        changed=dict(trace,ah=np.array([0.,-.01,0.,-.01]))
        altered,v2,soc2,_=simulate(model,changed)
        np.testing.assert_array_equal(predicted,v2)
        np.testing.assert_array_equal(soc,soc2)
        self.assertGreater(altered['counter_error_ah'],.3)

    def test_source_specific_charge_cutoff_sets_initial_energy(self):
        model=dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.01,.01],r1_ohm=.02,
                   polarization_capacitance_f=500.,c20_discharge_capacity_ah=3.)
        trace=dict(time=np.array([0.,10.]),current=np.zeros(2),voltage=np.full(2,4.),ah=np.zeros(2))
        _,v,_,rc=simulate(model,trace,charge_cutoff_a=.01)
        self.assertAlmostEqual(v[0],4.0002)
        self.assertAlmostEqual(rc['capacitor_energy_j'][0],.5*500*.0002**2)
        self.assertLess(abs(rc['residual_j']).max(),1e-12)


if __name__=='__main__':
    unittest.main()
