import unittest
import numpy as np
from scripts.battery_models.hg2_coulomb_efficiency import response
from scripts.battery_models.hg2_coulomb_coupled import predict


CFG=dict(age_temp='25',I_chg_max_cyc_A='3',I_dischg_max_cyc_A='-3',V_min_cyc_V='2.5',V_max_cyc_V='4.2')


class CoulombObservation(unittest.TestCase):
    def test_log_linear_starts_at_zero_with_positive_declining_rate(self):
        p=np.r_[np.log(.002),np.zeros(5),np.log(.0005),np.zeros(5),np.log(100.)]
        q=np.arange(0.,1001.)
        loss=response(p,CFG,q,'log_linear')
        self.assertEqual(loss[0],0.)
        self.assertTrue(np.all(np.diff(loss)>0))
        self.assertTrue(np.all(np.diff(loss,n=2)<0))
        np.testing.assert_allclose(loss[-1],.002*100*np.log(11)+.0005*1000,atol=1e-14)

    def test_charge_deficit_does_not_read_measured_loss_or_capacity(self):
        p=np.r_[np.log(.001),np.zeros(5),np.log(.5),np.zeros(5),np.log(.01),np.zeros(5)]
        c=dict(configuration=CFG,accepted_charge_ah=[0.,100.],predicted_damage=[0.,.1],leak_clock_days=[0.,20.])
        expected=predict(p,c)
        np.testing.assert_allclose(expected,[0.,.45],atol=1e-14)
        c.update(charge_imbalance_ah=[999.,-999.],capacity_loss_ah=[100.,-100.])
        np.testing.assert_array_equal(predict(p,c),expected)

    def test_negative_charge_is_rejected(self):
        with self.assertRaises(ValueError):response(np.zeros(6),CFG,np.array([0.,-1.]),'linear')


if __name__=='__main__':unittest.main()
