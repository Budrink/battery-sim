import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.linalg import expm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.cell_thermal import network,replay,multi_rc_heat,effective_pouch

CYL=dict(kind='cylinder',radius_m=.013,length_m=.065,wall_m=.00025,
         shell_density_kg_m3=7850.,shell_cp_j_kg_k=500.,shell_conductivity_w_m_k=15.)


class ThermalTest(unittest.TestCase):
    def test_equilibrium_and_exact_energy(self):
        n=network(CYL,2e6,1.,10.)
        t=np.array([0.,.2,2.,20.,50.,1000.]);energy=np.diff(t)*3.
        r=replay(n,t,energy,298.15,298.15,full_state=True)
        self.assertLess(max(abs(r['residual_j'])),1e-8)
        self.assertGreater(r['core_k'][-1],r['shell_k'][-1])
        zero=replay(n,t,np.zeros(len(t)-1),298.15,298.15,full_state=True)
        np.testing.assert_allclose(zero['state_k'],298.15,atol=1e-9)
        fine=replay(n,np.linspace(0,1000,101),np.full(100,30.),298.15,298.15,full_state=True)
        np.testing.assert_allclose(fine['state_k'][-1],r['state_k'][-1],atol=1e-8)

    def test_geometry_capacity_and_distinct_response(self):
        pouch=dict(kind='pouch',width_m=.05,length_m=.1,thickness_m=.006,wall_m=.0001,
                   shell_density_kg_m3=2000.,shell_cp_j_kg_k=1000.,shell_conductivity_w_m_k=.5)
        n=network(pouch,2e6,.5,10.)
        self.assertAlmostEqual(n['capacity'].sum(),60.)
        r=replay(n,[0.,100.],[100.],298.15,298.15)
        self.assertLess(abs(r['residual_j'][0]),1e-8)

    def test_ohmic_knot_crossings(self):
        trace=dict(time=np.array([0,3600],dtype=np.int32),current=np.array([-1.,-1.]),ah=np.array([0.,-1.]))
        model=dict(c20_discharge_capacity_ah=1.,soc=[0.,.5,1.],r0_ohm=[1.,3.,1.],rc_branches=[])
        q=multi_rc_heat(trace,model)
        self.assertAlmostEqual(q['heat_j'][0],7200.)

    def test_anisotropy_and_contact_retain_conservation(self):
        geometry=dict(CYL,axial_conductivity_ratio=10.,contents_contact_h_w_m2_k=600.)
        net=network(geometry,2e6,8.,20.,layers=12)
        out=replay(net,[0.,10.,100.],[50.,450.],298.15,298.15)
        self.assertLess(max(abs(out['residual_j'])),1e-8)
        self.assertGreater(out['core_k'][-1],out['shell_k'][-1])

    def test_effective_slab_matches_dimensioned_pouch(self):
        g=dict(kind='pouch',width_m=.05,length_m=.1,thickness_m=.006,wall_m=.0001,
            shell_density_kg_m3=2000.,shell_cp_j_kg_k=1000.,shell_conductivity_w_m_k=1e15)
        physical=network(g,2e6,.5,10.,layers=12)
        effective=effective_pouch(sum(physical['capacity'][:-1]),physical['capacity'][-1],
            2*.05*.1*.5/(.006/2-.0001),2*.05*.1*10,layers=12)
        x=replay(physical,[0.,10.,100.],[10.,90.],298.15,298.15)
        y=replay(effective,[0.,10.,100.],[10.,90.],298.15,298.15)
        np.testing.assert_allclose(x['shell_k'],y['shell_k'],atol=1e-9)
        self.assertLess(max(abs(y['residual_j'])),1e-8)

    def test_linear_ramp_charge_and_passive_heat(self):
        trace=dict(time=np.array([0.,10.]),current=np.array([0.,3.]),ah=np.array([0.,15/3600]),current_interpolation='linear')
        model=dict(c20_discharge_capacity_ah=1.,soc=[0.,1.],r0_ohm=[.2,.2],
            rc_branches=[dict(resistance_ohm=.1,capacitance_f=100.,tau_s=10.)])
        out=multi_rc_heat(trace,model)
        self.assertAlmostEqual(out['ohmic_heat_j'][0],6.)
        self.assertLess(out['rc_residual_j'],1e-10)


if __name__=='__main__':unittest.main()
