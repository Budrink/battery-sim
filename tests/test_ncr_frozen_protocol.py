import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import math

from scripts.battery_models.frozen_ncr_validation import prepare,execute
from scripts.battery_models.ncr18650b import CONDITIONS,MODEL
from scripts.battery_models.sources import digest


class FrozenProtocol(unittest.TestCase):
    def test_mid_check_profile_change_fails_even_when_curve_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);profile=root/'profile.json'
            profile.write_text(json.dumps(dict(parameters=dict(a=.1,power=1.))))
            plan=dict(output=str(root/'out'),profile_path=str(profile),profile_sha256=digest(profile),
                      source='unused',source_sha256='unused',final_cells=['2_101'],code={},
                      protocol='L214',condition=CONDITIONS['L214'],scope='isolated test',
                      acceptance=dict(rmse_fraction_max=.03,max_abs_fraction_max=.06,minimum_reference_count=10))
            refs=[dict(positive_nominal_charges=i*100,capacity_ah=3*math.exp(-.1*i/10),days=i) for i in range(10)]
            def changed(*args):
                profile.write_text(json.dumps(dict(parameters=dict(a=100.,power=1.))))
                return dict(protocol='L214',condition=CONDITIONS['L214'],references=refs)
            with patch('scripts.battery_models.frozen_ncr_validation.verify',return_value=plan),patch('scripts.battery_models.ncr18650b._extract_verified_path',side_effect=changed):
                report=execute(root/'plan.json')
            self.assertFalse(report['accepted'])
            self.assertFalse(report['gates']['parameters_unchanged'])
            self.assertAlmostEqual(report['final_predicted_capacity_ah'],refs[-1]['capacity_ah'])
            self.assertTrue((root/'plan.access.json').exists())

    def test_already_opened_cell_cannot_be_declared_independent_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plans=root/'plans';plans.mkdir();cell='2_101'
            target=root/'final.h5';target.write_bytes(b'not decoded')
            profile=root/'profile.json';profile.write_text(json.dumps(dict(model_id=MODEL,parameters=dict(
                model_id=MODEL,protocol='L214',condition=CONDITIONS['L214'],final_validation_opened=False,
                training_cells=['2_102'],development_cells=['2_103']))))
            md5=hashlib.md5(target.read_bytes()).hexdigest()
            policy=root/'policy.json';policy.write_text(json.dumps(dict(model_id=MODEL,files=[dict(
                physical_cell=cell,role='final_validation',path='final.h5',publisher_md5=md5,bytes=target.stat().st_size)])))
            (root/'source-manifest.json').write_text(json.dumps(dict(files=[dict(path='final.h5',status='verified',
                checksum='md5:'+md5,sha256=digest(target))])))
            (plans/'old.access.json').write_text(json.dumps(dict(cells=[cell],source_sha256=digest(target))))
            with self.assertRaisesRegex(ValueError,'already opened'):
                prepare(profile,root,policy,plans,root/'result',cell)
            self.assertFalse((root/'result').exists())


if __name__=='__main__':unittest.main()
