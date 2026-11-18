import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibration.lid_diagnostic import lid_variant,event_report


class LidDiagnosticTests(unittest.TestCase):
    def test_only_top_material_rate_changes(self):
        top=dict(material_id='steel',conductivity_w_per_m_k=[15]*3)
        shell=dict(material_id='steel',conductivity_w_per_m_k=[15]*3,
                   damage_rate_per_s=.01,face_materials={'+z':top,'-z':copy.deepcopy(top)},
                   contents_connectivity_per_m2={'damage_rate_at_onset_per_s':1e-7})
        scene=dict(battery_models=[dict(shell=shell,contents={'conversion':{'rate':1}})],
                   assembly={'channels':[{'opening_pressure_pa':3e6}]})
        original=copy.deepcopy(scene)
        changed=lid_variant(scene)
        self.assertEqual(scene,original)
        self.assertEqual(changed['battery_models'][0]['shell']['face_materials']['+z']['damage_rate_per_s'],0.)
        del changed['battery_models'][0]['shell']['face_materials']['+z']['damage_rate_per_s']
        self.assertEqual(changed,original)

    def test_invalid_rate(self):
        for rate in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):lid_variant({},rate)

    def test_missing_events_not_invented(self):
        self.assertEqual(event_report([],'B17')['events'],{})
        self.assertIsNone(event_report([],'B17')['known_until_s'])


if __name__=='__main__':unittest.main()
