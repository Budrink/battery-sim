import io
import unittest
import numpy as np

from scripts.battery_models.a123_load_audit import measure


class DriveExposure(unittest.TestCase):
    def test_source_error_and_clock_restart_are_not_bridged(self):
        data='Time Stamp,Step,Status,Prog Time,Step Time,Cycle,Cycle Level,Procedure,Voltage,Current,Temperature,Capacity,WhAccu,Cnt,\nunits\n'
        for seconds,status in [(0,'TABLE'),(1,'TABLE'),(2,'ERR'),(3,'TABLE'),(4,'TABLE'),(2,'TABLE'),(3,'TABLE')]:
            values='failure,,,,,' if status=='ERR' else '3.3,2,25,0,0,31'
            data+=f'now,64,{status},00:00:{seconds:02d},0,1,2,p,{values},\n'
        report=measure(io.BytesIO(data.encode()))
        self.assertEqual(report['observed_table_seconds'],3.)
        self.assertAlmostEqual(report['positive_ah']*3600,6.)
        self.assertEqual(report['backward_clock_intervals'],1)
        self.assertEqual(report['backward_clock_seconds'],2.)
        self.assertEqual(report['nonmeasurement_messages'][0]['status'],'ERR')

    def test_pause_and_missing_intervals_not_invented_as_drive(self):
        data='Time Stamp,Step,Status,Prog Time,Step Time,Cycle,Cycle Level,Procedure,Voltage,Current,Temperature,Capacity,WhAccu,Cnt,\nunits\n'
        for seconds,current,status in [(0,-2,'TABLE'),(1,2,'TABLE'),(2,2,'TABLE'),(20,100,'TABLE'),(21,100,'PAU')]:
            data+=f'now,64,{status},00:00:{seconds:02d},0,1,2,p,3.3,{current},25,0,0,31,\n'
        report=measure(io.BytesIO(data.encode()),current_rule='linear')
        self.assertEqual(report['drive_cycles'],1)
        self.assertEqual(report['observed_table_seconds'],2.)
        self.assertEqual(report['missing_table_interval_seconds'],18.)
        self.assertAlmostEqual(report['positive_ah']*3600,2.5)
        self.assertAlmostEqual(report['negative_magnitude_ah']*3600,.5)
        self.assertAlmostEqual(report['current_rms_a'],np.sqrt((4/3+4)/2))
        held=measure(io.BytesIO(data.encode()),current_rule='right_hold')
        self.assertAlmostEqual(held['positive_ah']*3600,4.)
        self.assertEqual(held['negative_magnitude_ah'],0.)
        self.assertEqual(held['current_rms_a'],2.)


if __name__=='__main__':unittest.main()
