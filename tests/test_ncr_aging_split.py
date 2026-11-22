import json
from pathlib import Path
import tempfile
import unittest
import hashlib

from scripts.battery_models.ncr_aging_split import training_allowed


class AgingSplitTests(unittest.TestCase):
    def test_coverage_extension_preserves_final_and_separate_development(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'split.json';path=root/'extension.json'
            base.write_text(json.dumps(dict(files=[dict(physical_cell=c,role=r) for c,r in [('a','development_check'),('b','development_check'),('c','final_validation')]])))
            extension=dict(kind='training_coverage_extension',final_opened=False,base_policy=str(base),base_policy_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),added_fit_cells=['a'],retained_development_cells=['b'],reason='Missing training protocol after input refusals')
            path.write_text(json.dumps(extension))
            self.assertTrue(training_allowed('a','development_check',fit_extension_plan=path))
            self.assertFalse(training_allowed('b','development_check',fit_extension_plan=path))
            self.assertFalse(training_allowed('c','final_validation',fit_extension_plan=path))
            extension['added_fit_cells'].append('c');path.write_text(json.dumps(extension))
            with self.assertRaises(ValueError):training_allowed('a','development_check',fit_extension_plan=path)
            extension['added_fit_cells']=['a'];path.write_text(json.dumps(extension));base.write_text(base.read_text()+' ')
            with self.assertRaises(ValueError):training_allowed('a','development_check',fit_extension_plan=path)

    def test_prior_fit_evidence_never_unseals_final_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'plan.json'
            path.write_text(json.dumps(dict(final_opened=False,fit=['2_079','sealed'])))
            self.assertFalse(training_allowed('2_079','development_check'))
            self.assertTrue(training_allowed('2_079','development_check',path))
            self.assertFalse(training_allowed('2_118','development_check',path))
            self.assertFalse(training_allowed('sealed','final_validation',path))
            self.assertTrue(training_allowed('2_081','fit'))
