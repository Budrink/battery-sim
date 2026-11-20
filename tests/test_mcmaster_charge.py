import csv
import tempfile
import unittest
import numpy as np
from pathlib import Path
from scripts.battery_models.mcmaster_charge import read_charge
from scripts.battery_models.sources import digest
from scripts.battery_models.coupled_charge_pairs import join_drive_charge


class ChargeInput(unittest.TestCase):
    def test_join_carries_soc_and_idle_is_zero_current(self):
        a=dict(time=np.array([0.,3600.]),current=np.array([0.,-1.]),temperature_c=np.array([25.,30.]),voltage=np.array([4.,3.]),soc=np.array([1.,.5]))
        b=dict(time=np.array([0.,3600.]),current=np.array([.05,1.]),temperature_c=np.array([30.,31.]),voltage=np.array([3.,4.]))
        joined,n=join_drive_charge(a,b,600.,2.)
        self.assertEqual(joined['soc'][n],.5)
        self.assertEqual(joined['soc'][-1],1.)
        self.assertEqual(joined['time'][n],4200.)

    def test_declared_step_and_cv_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'123_Charge3.csv';mat=root/'03-18-19_18.16 123_Charge3_25degC_cell.mat'
            header=['Time Stamp','Procedure','Step','Status','Prog Time','Step Time','Current','Voltage','Temperature','Capacity']
            rows=[['x','charge','1','PAU','00:00:00','00:00:00',0,3.5,25,0],
                  ['x','charge','1','PAU','00:01:00','00:01:00',0,3.5,25,0],
                  ['x','charge','2','CHA','00:02:00','00:01:00',2,3.8,26,2/60],
                  ['x','charge','2','CHA','00:03:00','00:02:00',1,4.2,27,2/60+1.5/60],
                  ['x','charge','3','PAU','00:04:00','00:01:00',0,4.1,26,2/60+1.5/60]]
            with path.open('w') as f:
                w=csv.writer(f);w.writerow(header);w.writerow(['units']);w.writerows(rows)
            manifest=dict(root=str(root),files=[dict(path=path.name,metadata=dict(content_details=dict(sha256_hash=digest(path))))])
            coarse=read_charge(mat,manifest,1.);fine=read_charge(mat,manifest,.25)
            self.assertLess(fine['counter_max_error_ah'],coarse['counter_max_error_ah'])
            self.assertLess(fine['counter_max_error_ah'],4e-5)
            self.assertEqual(fine['time'][-1],240.)
            self.assertTrue(all(fine['current'][fine['time']<60]==0))
            self.assertTrue(all(fine['current'][fine['time']>180]==0))


if __name__=='__main__':unittest.main()
