import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.battery_models.characterization import SOC, filtered_current
from scripts.battery_models.mcmaster_cc import read_csv_blocks
from scripts.battery_models.samsung_joint import solve


class McMasterCC(unittest.TestCase):
    def test_both_discharge_steps_retained_across_recharge(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'source.csv'
            header='Time Stamp,Procedure,Step,Status,Prog Time,Step Time,Voltage,Current,Capacity,Temperature\n'
            rows=[]
            for k in range(3):rows.append(f'x,main,36,DCH,00:0{k+1}:00,00:0{k+1}:00,3.9,-3,{-k*.05},25\n')
            rows.append(rows[-1])
            rows.append('x,charge,5,CHA,00:04:00,00:01:00,4.2,0.01,3,25\n')
            for k in range(3):rows.append(f'x,main,42,DCH,00:0{k+5}:00,00:0{k+1}:00,3.8,-6,{-k*.1},25\n')
            path.write_text(header+',,,,,,,,,\n'+''.join(rows))
            blocks=read_csv_blocks(path)
            self.assertEqual(len(blocks),2)
            self.assertEqual(blocks[0][0]['duplicate_rows_removed'],1)
            self.assertEqual(blocks[1][0]['step'],'42')
            self.assertEqual(blocks[1][0]['preceding_charge_last_row']['Current'],'0.01')
            np.testing.assert_array_equal(blocks[1][0]['time'],[60,120,180])
            np.testing.assert_array_equal(blocks[1][0]['current'],[-6,-6,-6])

    def test_joint_fit_recovers_known_rc_with_preexisting_cc_state(self):
        seed=dict(ocv_v=(3+SOC).tolist(),r0_ohm=[.012]*len(SOC),r1_ohm=.015,
                  c20_discharge_capacity_ah=3.,tau_s=30.)
        rows=[]
        for cc in (False,True):
            t=np.arange(0.,1801.,10.)
            i=np.full_like(t,-1.) if cc else np.where((t//30)%2==0,-4.,0.)
            elapsed=60. if cc else 0.;initial_i=-1. if cc else 0.
            ah=initial_i*elapsed/3600+np.r_[0.,np.cumsum(np.diff(t)*i[1:]/3600)]
            rc=filtered_current(t,i[:,None],10.,'right_hold')[:,0]
            rc+=initial_i*-np.expm1(-elapsed/10)*np.exp(-t/10)
            v=3+(1+ah/3)+i*.01+rc*.02
            rows.append(dict(trace=dict(time=t,current=i,ah=ah,voltage=v),initial_elapsed_s=elapsed,
                initial_current_a=initial_i,weight=.5,selected=np.ones(len(t),dtype=bool),check=(t//300).astype(int)%5==4))
        model=solve(rows,seed)
        self.assertEqual(model['tau_s'],10.)
        self.assertLess(min(r['fit_block_rmse_v'] for r in model['selection']),1e-4)


if __name__=='__main__':unittest.main()
