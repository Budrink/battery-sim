import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import h5py
from unittest.mock import patch
from scripts.battery_models.ncr18650b import Source, capacity_repeats, counter_throughput
from scripts.battery_models.ncr18650b import _extract_verified_path
from scripts.battery_models.ncr18650b_development import evaluate
from scripts.battery_models.sources import digest


class SourceBoundary(unittest.TestCase):
    def test_unqualified_clock_is_allowed_only_before_initial_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cell.h5'
            def write(bad_position):
                info=np.array([(k,b'L03' if k==bad_position else b'RTP25',float(k)) for k in range(6)],
                              dtype=[('idtest','i4'),('expname','S8'),('startdatetime','f8')])
                with h5py.File(path,'w') as f:
                    f['info']=info;tests=f.create_group('tests')
                    for k in range(6):
                        g=tests.create_group(f'test_{k:04}')
                        for name,value in dict(test_time=[10.,0.] if k==bad_position else [0.,1.],
                            chargecap=[0.,1.],dischargecap=[0.,1.],current=[0.,0.],voltage=[4.,2.5],
                            temperature=[25.,25.],stepindex=[1.,1.]).items():g[name]=value
            repeats=[dict(end_s=1.,capacity_ah=3.,temperature_median_c=25.)]*2
            write(0)
            with patch('scripts.battery_models.ncr18650b.capacity_repeats',return_value=repeats):
                with self.assertRaisesRegex(ValueError,'Invalid physical time'):
                    _extract_verified_path(path,'test','fit')
                case=_extract_verified_path(path,'test','fit',initial_reference_boundary=True)
                self.assertEqual(len(case['unqualified_pre_reference_tests']),1)
                self.assertEqual(len(case['references']),5)
                self.assertEqual(case['references'][0]['positive_nominal_charges'],0.)
                write(2)
                with self.assertRaisesRegex(ValueError,'Invalid physical time'):
                    _extract_verified_path(path,'test','fit',initial_reference_boundary=True)

    def test_development_refuses_final_before_opening_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            profile=root/'profile.json'
            profile.write_text(json.dumps(dict(model_id='panasonic-ncr18650b',protocol='L35',training_cells=['2_012'])))
            (root/'manifest.json').write_text(json.dumps(dict(cases=[dict(
                id='missing',protocol='L35',split='final_validation')])) )
            with self.assertRaisesRegex(ValueError,'Only development'):
                evaluate(profile,root,root/'output')

    def test_development_does_not_use_later_measured_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);profile=root/'profile.json';case_path=root/'2_013.json'
            profile.write_text(json.dumps(dict(model_id='panasonic-ncr18650b',protocol='L35',
                training_cells=['2_012'],condition={'temperature_c':40},a=.2,power=1.)))
            case=dict(model_id='panasonic-ncr18650b',id='2_013',protocol='L35',split='development_check',
                condition={'temperature_c':40},references=[dict(positive_nominal_charges=0.,capacity_ah=3.,days=0.),
                    dict(positive_nominal_charges=1000.,capacity_ah=2.5,days=300.)])
            predictions=[]
            for number,end_capacity in enumerate([2.5,1.8]):
                case['references'][-1]['capacity_ah']=end_capacity
                case_path.write_text(json.dumps(case))
                (root/'manifest.json').write_text(json.dumps(dict(cases=[dict(id='2_013',protocol='L35',
                    split='development_check',derived_sha256=digest(case_path))])))
                report=evaluate(profile,root,root/str(number))
                predictions.append(report['2_013']['final_predicted_capacity_ah'])
            self.assertEqual(predictions[0],predictions[1])
            self.assertAlmostEqual(predictions[0],3*np.exp(-.2))

    def test_final_cell_refused_before_file_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);policy=root/'split.json'
            policy.write_text(json.dumps(dict(model_id='panasonic-ncr18650b',files=[dict(
                physical_cell='2_011',role='final_validation',path='missing.h5')])) )
            (root/'source-manifest.json').write_text('{"files":[]}')
            with self.assertRaisesRegex(ValueError,'sealed'):
                Source(root,policy).checked('2_011')

    def test_counter_resets_do_not_erase_prior_throughput(self):
        total,resets,noise=counter_throughput([0.,1.,2.,0.,.5,1.,.9999999,2.])
        self.assertEqual(resets,1)
        self.assertAlmostEqual(total[-1],4.0000001)
        self.assertAlmostEqual(noise,.0000001)

    def test_complete_discharge_is_kept_despite_aged_voltage_sag(self):
        t=np.arange(0.,3601.,60.)
        i=np.full(len(t),-3.35);i[0]=0.
        v=np.linspace(3.6,2.5,len(t));v[0]=4.19
        step=np.full(len(t),28);step[0]=27
        q=3.35*t/3600;q[1]=0.
        data=dict(test_time=t,current=i,voltage=v,stepindex=step,
                  dischargecap=q,temperature=np.full(len(t),30.))
        result=capacity_repeats(data)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['capacity_ah'],3.35)
        data['voltage'][-1]=3.0
        self.assertEqual(capacity_repeats(data),[])


if __name__=='__main__':unittest.main()
