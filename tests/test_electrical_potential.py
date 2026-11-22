import unittest
import numpy as np

from scripts.battery_models.electrical_potential import remove_fresh_series_drop
from scripts.battery_models.thermal_maturation import Simulator


class ElectricalPotentialTests(unittest.TestCase):
    def test_signed_series_term_is_removed_without_removing_polarization(self):
        current=np.array([-4.7,0.,1.6])
        temperature=np.array([0.,25.,45.])
        r=.06*np.exp(4.2*(298.15/(temperature+273.15)-1))
        surface=np.array([3.5,3.8,4.])
        polarization=np.array([-.08,0.,.03])
        terminal=surface+polarization+current*r
        np.testing.assert_allclose(remove_fresh_series_drop(terminal,current,temperature,.06,4.2),surface+polarization,atol=1e-15)
        np.testing.assert_array_equal(remove_fresh_series_drop(surface,0.,temperature,.06,4.2),surface)

    def test_forcing_identity_is_checked_before_integration(self):
        solver=Simulator.__new__(Simulator)
        metadata={'potential_law':'fresh-ohmic','electrical_sha256':'frozen-a'}
        case={'joint_metadata':metadata,'calendar_joint_metadata':metadata}
        with self.assertRaisesRegex(ValueError,'potential boundary'):
            solver.history([],case,{})
        with self.assertRaisesRegex(ValueError,'electrical identity'):
            solver.history([],case,{'forcing_potential':'fresh-ohmic','forcing_electrical_sha256':'different'})

    def test_invalid_physical_boundary_is_rejected(self):
        for args in [(3.7,1.,-273.15,.06,4.),(3.7,1.,25.,0.,4.),(np.nan,1.,25.,.06,4.)]:
            with self.assertRaises(ValueError):remove_fresh_series_drop(*args)
