import tempfile
import unittest
import json
import io
from pathlib import Path
import numpy as np
from scipy.io import savemat
from scripts.battery_models.characterization import filtered_current, load, SOC, evaluate
from scripts.battery_models.splits import Policy
from scripts.battery_models.polarization import ledger, variable_resistance
from scripts.battery_models.oxford import calibration_cells
from scripts.battery_models.panasonic_pf import design as pf_design
from scripts.battery_models.heat_bridge import replay_interval_energy, dissipative_heat
from scripts.battery_models.hg2_joint import charge_audit
from scripts.battery_models.hg2_feedback import dissipative_feedback, warm_parameters
from scripts.battery_models.hg2_lifetime_feedback import positive_charge, closed_soc
from scripts.battery_models.frozen_electrical_validation import execute as execute_electrical_validation
from scripts.battery_models.e66 import finite_prefix, ocv_prior
from scripts.battery_models.samsung_aging import rows as aging_rows, extract as aging_extract, COLUMNS
from scripts.battery_models.frozen_aging_validation import content_hash, verify as verify_validation, execute as execute_validation
from scripts.battery_models.sources import digest
from scripts.hg2.thermal_network import ThermalNetwork


class ElectricalReference(unittest.TestCase):
    def test_pf_right_hold_preserves_missing_block_boundary(self):
        trace=dict(time=np.array([0.,10.,1000.,1010.]),current=np.array([0.,-2.,0.,-3.]),
                   ah=np.array([0.,-.01,-1.,-1.01]),current_interpolation='right_hold')
        matrix,sections=pf_design(trace,3.,10.)
        self.assertEqual(len(sections),2)
        np.testing.assert_allclose(matrix[:,2*len(SOC)],[0.,-2*(1-np.exp(-1)),0.,-3*(1-np.exp(-1))])
        # Unknown gap energy is not invented: the two independent initial RC
        # columns begin at one only in their own observed continuous section.
        np.testing.assert_allclose(matrix[:,2*len(SOC)+1:],[[1.,0.],[np.exp(-1),0.],[0.,1.],[0.,np.exp(-1)]])

    def test_lifetime_exposure_crossing_and_no_soc_reset(self):
        t=np.array([0.,3600.,7200.]);i=np.array([-2.,2.,-2.])
        np.testing.assert_allclose(positive_charge(t,i),[0.,.5,1.])
        np.testing.assert_allclose(closed_soc(t,np.ones(3),np.full(3,2.),.5),[.5,1.,1.5])

    def test_electrical_validation_refuses_changed_profile_before_target_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);profile=root/'profile.json';policy=root/'policy.json';readme=root/'readme.txt'
            for p in (profile,policy,readme):p.write_text('{}')
            plan=dict(profile_path=str(profile),profile_sha256=digest(profile),policy_path=str(policy),policy_sha256=digest(policy),
                      readme=str(readme),readme_sha256=digest(readme),code={},files=[],output=str(root/'output'))
            path=root/(content_hash(plan)+'.json');path.write_text(json.dumps(plan))
            profile.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError,'Frozen profile changed'):execute_electrical_validation(path)
            self.assertFalse((root/'output').exists());self.assertFalse(path.with_suffix('.access.json').exists())

    def test_thermal_chunking_preserves_nonuniform_state_and_energy(self):
        mesh=dict(max_final_relative_conductance_change=0.,objects=[dict(id='HG2'),dict(id='shell')],
                  volumes=[dict(object=0,capacity_j_per_k=10.),dict(object=1,capacity_j_per_k=2.)],
                  links=[dict(a=0,b=1,g_w_per_k=1.,series_resistance_k_per_w=0.),
                         dict(a=1,b=-1,g_w_per_k=.2,series_resistance_k_per_w=0.)])
        network=ThermalNetwork(mesh);t=np.array([0.,3.,10.,30.,60.]);e=np.array([5.,12.,-2.,0.]);bath=np.full(5,300.)
        full,balance=replay_interval_energy(network,t,e,bath,300.)
        first,b1,state=replay_interval_energy(network,t[:3],e[:2],bath[:3],300.,return_final_state=True)
        last,b2=replay_interval_energy(network,t[2:],e[2:],bath[2:],state)
        for name in full:np.testing.assert_allclose(full[name],np.r_[first[name],last[name][1:]],atol=1e-11)
        self.assertAlmostEqual(balance['stored_change_j'][-1],b1['stored_change_j'][-1]+b2['stored_change_j'][-1],places=10)
        self.assertAlmostEqual(balance['boundary_out_j'][-1],b1['boundary_out_j'][-1]+b2['boundary_out_j'][-1],places=10)

    def test_feedback_chunking_keeps_rc_state_and_heat(self):
        model=dict(soc=SOC.tolist(),r0_ohm=np.linspace(.01,.03,len(SOC)).tolist(),
                   r1_ohm=.02,tau_s=40.,polarization_capacitance_f=2000.,
                   c20_discharge_capacity_ah=3.,ocv_v=np.linspace(3.,4.2,len(SOC)).tolist())
        profile=dict(temperature_groups={'25degC':model,'40degC':model})
        t=np.array([0.,1.,10.,20.,31.]);i=np.array([0.,3.,-1.,0.,2.]);soc=np.array([.1,.2,.9,.5,.7])
        core=np.full(len(t),300.);factor=np.linspace(1,1.5,len(t))
        full=dissipative_feedback(profile,t,i,soc,core,r0_factor=factor)
        first=dissipative_feedback(profile,t[:3],i[:3],soc[:3],core[:3],r0_factor=factor[:3])
        last=dissipative_feedback(profile,t[2:],i[2:],soc[2:],core[2:],initial_rc_v=first['rc']['voltage_v'][-1],r0_factor=factor[2:])
        np.testing.assert_allclose(full['heat_j'],np.r_[first['heat_j'],last['heat_j']],atol=1e-12)
        np.testing.assert_allclose(full['voltage_v'],np.r_[first['voltage_v'],last['voltage_v'][1:]],atol=1e-12)

    def test_warm_feedback_reduces_to_frozen_heat_at_reference_temperature(self):
        model=dict(soc=SOC.tolist(),r0_ohm=np.linspace(.01,.03,len(SOC)).tolist(),
                   r1_ohm=.02,tau_s=40.,polarization_capacitance_f=2000.,
                   c20_discharge_capacity_ah=3.,ocv_v=np.linspace(3.,4.2,len(SOC)).tolist())
        import copy
        hot=copy.deepcopy(model);hot['r0_ohm']=(np.array(hot['r0_ohm'])*.8).tolist()
        profile=dict(temperature_groups={'25degC':model,'40degC':hot})
        t=np.array([0.,1.,10.,20.]);i=np.array([0.,3.,-1.,0.]);soc=np.array([.5,.5001,.5002,.5])
        old=dissipative_heat(dict(time=t,current=i,ah=3*(soc-1)),model)
        new=dissipative_feedback(profile,t,i,soc,np.full(4,298.15))
        np.testing.assert_allclose(new['heat_j'],old['heat_j'],atol=1e-11)
        hotter=dissipative_feedback(profile,t,i,soc,np.full(4,313.15))
        np.testing.assert_allclose(hotter['ohmic_heat_j'],.8*new['ohmic_heat_j'],atol=1e-11)
        hot['polarization_capacitance_f']=1000.
        with self.assertRaisesRegex(ValueError,'common fixed capacitance'):
            warm_parameters(profile,soc,np.full(4,300.))

    def test_resistance_changes_preserve_capacitor_state_and_account_energy(self):
        t=np.array([0.,1.,1.,3.,10.]);r=np.array([.01,.1,.2,.005]);cap=2000.
        result=variable_resistance(t,np.zeros_like(t),r,cap,initial_v=.15)
        expected=.15*np.exp(-np.r_[0.,np.cumsum(np.diff(t)/(r*cap))])
        np.testing.assert_allclose(result['voltage_v'],expected,atol=1e-14)
        self.assertEqual(result['capacitor_energy_j'][1],result['capacitor_energy_j'][2])
        np.testing.assert_allclose(result['resistor_heat_j'],-np.diff(.5*cap*expected**2),atol=1e-12)
        self.assertLess(np.max(abs(result['residual_j'])),1e-12)

    def test_variable_resistance_agrees_with_independent_ode_work_and_heat(self):
        from scipy.integrate import solve_ivp
        t=np.array([0.,.01,2.,8.,20.]);i=np.array([0.,5.,-3.,1.,0.])
        r=np.array([.01,.05,.008,.03]);cap=1700.;state=np.array([.02,0.,0.])
        result=variable_resistance(t,i,r,cap,initial_v=state[0])
        for k,dt in enumerate(np.diff(t)):
            def rhs(s,y):
                current=i[k]+(i[k+1]-i[k])*s/dt
                return [(current-y[0]/r[k])/cap,current*y[0],y[0]**2/r[k]]
            state=solve_ivp(rhs,(0,dt),state,method='DOP853',rtol=1e-12,atol=1e-13).y[:,-1]
        self.assertAlmostEqual(result['voltage_v'][-1],state[0],places=11)
        self.assertAlmostEqual(result['branch_work_j'].sum(),state[1],places=10)
        self.assertAlmostEqual(result['resistor_heat_j'].sum(),state[2],places=10)

    def test_right_endpoint_current_preserves_full_discharge_and_rc_heat(self):
        t=np.array([0.,100.]);i=np.array([0.,-20.]);r=.01;tau=10.
        v=r*filtered_current(t,i[:,None],tau,'right_hold')[:,0]
        np.testing.assert_allclose(v,[0.,-.2*(1-np.exp(-10))],atol=1e-14)
        b=ledger(t,i,v,r,tau,'right_hold')
        exact=r*400*(100-2*tau*(1-np.exp(-10))+tau/2*(1-np.exp(-20)))
        self.assertAlmostEqual(b['resistor_heat_j'][0],exact,places=10)
        self.assertLess(abs(b['residual_j'][0]),1e-10)
        trace=dict(time=t,current=i,ah=np.array([0.,-20*100/3600]),voltage=4+i*.02+v,
                   source_sha256='synthetic',current_interpolation='right_hold')
        model=dict(c20_discharge_capacity_ah=65.,tau_s=tau,ocv_v=[4.]*len(SOC),
                   r0_ohm=[.02]*len(SOC),r1_ohm=r,soc=SOC.tolist())
        report,_=evaluate(model,trace)
        self.assertLess(report['counter_vs_current_max_error_ah'],1e-14)
        self.assertLess(report['voltage_rmse_v'],1e-14)
        heat=dissipative_heat(trace,model)
        self.assertAlmostEqual(heat['ohmic_heat_j'][0],800.,places=10)
        self.assertAlmostEqual(heat['heat_j'][0],800.+exact,places=10)

    def test_frozen_validation_refuses_changed_parameters_before_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paths={k:root/(k+'.json') for k in ('profile','source','policy')}
            plan=dict(output=str(root/'output'),code={})
            for k,p in paths.items():
                p.write_text('{}')
                plan[k if k=='source' else k+'_path']=str(p)
                plan[k+'_sha256']=digest(p)
            path=root/(content_hash(plan)+'.json');path.write_text(json.dumps(plan))
            self.assertEqual(verify_validation(path),plan)
            paths['profile'].write_text('{"refitted":true}')
            with self.assertRaisesRegex(ValueError,'Frozen profile changed'):
                execute_validation(path)
            self.assertFalse((root/'output').exists())
            self.assertFalse(path.with_suffix('.access.json').exists())
            plan['output']='somewhere-else';path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'plan was modified'):
                verify_validation(path)

    def test_aging_sheet_never_decodes_sealed_numeric_columns(self):
        xml=b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="38"><c r="D38"><v>0</v></c><c r="E38"><v>3</v></c><c r="R38"><v>must-not-decode</v></c></row></sheetData></worksheet>'
        self.assertEqual(list(aging_rows(io.BytesIO(xml),{'D','E'})),[(38,{'D':0.,'E':3.})])
        final='CONSTANT CURRENT SECOND CELL'
        policy=dict(model_id='samsung-inr21700-30t',fit=[n for n in COLUMNS if n!=final],
                    development_check=[],final_validation=[final])
        with self.assertRaisesRegex(ValueError,'sealed'):
            aging_extract(Path('/nonexistent-must-not-open.xlsx'),policy,[final])

    def test_e66_missing_rows_stop_prefix_without_joining_later_data(self):
        t=np.arange(42.)
        raw=dict(Time=t,Voltage=np.full(42,4.),Current=np.zeros(42),
                 Ah=np.zeros(42),Battery_Temp_degC=np.full(42,25.))
        raw['Current'][35]=np.nan
        trace=finite_prefix(raw)
        self.assertEqual(trace['nonfinite_suffix_rows_excluded'],7)
        np.testing.assert_array_equal(trace['time'],t[:35])
        raw['Current'][0]=np.nan
        with self.assertRaisesRegex(ValueError,'Insufficient'):
            finite_prefix(raw)

    def test_e66_cold_ocv_uses_warm_capacity_without_stretching_soc(self):
        ah=np.linspace(0,-40,100)
        trace=dict(time=np.arange(100.),ah=ah,current=np.full(100,-3.25),voltage=4+ah/60)
        ocv,support=ocv_prior(trace,60.)
        self.assertAlmostEqual(support[0],1/3)
        # Source only covers SOC >= 1/3; half SOC is not half cold capacity.
        self.assertAlmostEqual(ocv[np.flatnonzero(SOC==.5)[0]],3.5)
        self.assertAlmostEqual(ocv[0],4-40/60)

    def test_soc_audit_uses_only_preceding_capacity_without_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'capacity.csv').write_text('timestamp_s,capacity_ah\n1,2\n100,20\n')
            case=dict(inputs={str(root/'pulses.csv'):'test'},absolute_start_timestamp_s=10,
                      time_s=np.array([0.,3600.,7200.]),current_a=np.ones(3),
                      soc_percent=np.array([50.,100.,150.]))
            report,soc=charge_audit(case)
            self.assertEqual(report['initial_measured_capacity_ah'],2.)
            np.testing.assert_allclose(soc,[.5,1.,1.5])

    def test_interval_heat_matches_exact_bath_solution_and_ledger(self):
        mesh=dict(max_final_relative_conductance_change=0.,objects=[dict(id='HG2')],
                  volumes=[dict(object=0,capacity_j_per_k=10.)],
                  links=[dict(a=0,b=-1,g_w_per_k=2.,series_resistance_k_per_w=0.)])
        network=ThermalNetwork(mesh)
        t=np.array([0.,.3,2.,10.]);bath=np.full(len(t),300.)
        response,balance=replay_interval_energy(network,t,4*np.diff(t),bath,300.)
        np.testing.assert_allclose(response['HG2'],300+2*(1-np.exp(-t/5)),atol=1e-12)
        self.assertLess(np.max(abs(balance['residual_j'])),1e-11)

    def test_heat_bridge_integrates_current_squared_across_soc_knots(self):
        trace=dict(time=np.array([0.,2.]),current=np.array([-1.,-3.]),ah=np.array([0.,-1.]))
        model=dict(soc=[0.,.5,1.],r0_ohm=[.1,.3,.1],r1_ohm=.02,tau_s=3.,c20_discharge_capacity_ah=1.)
        result=dissipative_heat(trace,model)
        # Independent dense quadrature, including a resistance slope change.
        x=np.linspace(0,1,100001)
        expected=2*np.trapz(np.interp(1-x,model['soc'],model['r0_ohm'])*(1+2*x)**2,x)
        self.assertAlmostEqual(result['ohmic_heat_j'][0],expected,places=8)
        self.assertGreater(result['rc']['capacitor_energy_j'][-1],0.)
        self.assertLess(np.max(abs(result['rc']['residual_j'])),1e-10)

    def test_missing_pf_current_is_not_interpolated_as_rest(self):
        trace = dict(time=np.array([0.,1.,2.,1000.,1001.]),
                     current=np.array([-1.,-1.,0.,-2.,0.]), ah=np.zeros(5))
        matrix, sections = pf_design(trace,2.9,10.)
        self.assertEqual([(s.start,s.stop) for s in sections],[(0,3),(3,5)])
        rc_column=2*len(SOC)
        self.assertEqual(matrix[3,rc_column],0.)
        # Unknown polarization is a separate initial state for each block.
        np.testing.assert_allclose(matrix[:,rc_column+1], [1.,np.exp(-.1),np.exp(-.2),0.,0.])
        np.testing.assert_allclose(matrix[:,rc_column+2], [0.,0.,0.,1.,np.exp(-.1)])

    def test_oxford_validation_cells_cannot_overlap_training(self):
        policy = dict(model_id='kokam-slpb533459h4', fit=['Cell1','Cell2','Cell3','Cell5'],
                      development_check=['Cell6','Cell7'], final_validation=['Cell4','Cell8'])
        fit, development = calibration_cells(policy)
        self.assertTrue(set(fit + development).isdisjoint(policy['final_validation']))
        policy['fit'].append('Cell4')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            calibration_cells(policy)

    def test_final_validation_cannot_be_read_by_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);policy=root/'policy.json';source=root/'sealed.mat'
            policy.write_text(json.dumps(dict(model_id='test-cell',files=[dict(
                path='sealed.mat',role='final_validation',sha256='deliberately-not-opened')],counts={})))
            gate=Policy(policy,root,'test-cell')
            with self.assertRaisesRegex(ValueError,'Final validation is sealed'):
                gate.allow_calibration_read(source)
            with self.assertRaisesRegex(ValueError,'different model'):
                Policy(policy,root,'other-cell')

    def test_rc_constant_and_ramp_on_irregular_physical_time(self):
        t=np.array([0.,.01,.2,1.,7.,40.]);tau=3.
        step=filtered_current(t,np.ones((len(t),1)),tau)[:,0]
        np.testing.assert_allclose(step,1-np.exp(-t/tau),atol=1e-14)
        ramp=filtered_current(t,t[:,None],tau)[:,0]
        np.testing.assert_allclose(ramp,t-tau*(1-np.exp(-t/tau)),atol=1e-14)

    def test_rc_energy_is_stored_then_released_as_heat(self):
        t=np.r_[np.linspace(0,60,601),np.linspace(60.1,300,2400)]
        i=np.where(t<=60,3.,0.);r=.03;tau=10.
        v=r*filtered_current(t,i[:,None],tau)[:,0]
        result=ledger(t,i,v,r,tau)
        self.assertLess(np.max(abs(result['residual_j'])),1e-8)
        self.assertGreater(result['capacitor_energy_j'][600],1.)
        self.assertGreater(result['resistor_heat_j'][601:].sum(),1.)
        self.assertAlmostEqual(result['branch_work_j'][601:].sum(),0.)
        self.assertGreaterEqual(result['resistor_heat_j'].min(),-1e-8)

    def test_both_sides_of_instantaneous_source_switch_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.mat'
            row=dict(Time=[0.,1.,1.],Voltage=[4.,3.9,3.8],Current=[-1.,-1.,-1.],
                     Ah=[0.,-.01,-.01],Battery_Temp_degC=[25.,25.,25.])
            savemat(p,dict(meas=row))
            loaded=load(p)
            self.assertEqual(len(loaded['time']),3)
            self.assertEqual(loaded['zero_duration_transitions_retained'],1)
            rc=filtered_current(loaded['time'],loaded['current'][:,None],3.)
            self.assertEqual(rc[1,0],rc[2,0])
            row['Voltage']=[4.,3.9,3.9];savemat(p,dict(meas=row))
            self.assertEqual(load(p)['duplicate_rows_removed'],1)

    def test_capacity_counter_and_signed_work(self):
        t=np.linspace(0,3600,101);i=np.full(len(t),-1.)
        model=dict(c20_discharge_capacity_ah=2.,tau_s=3.,ocv_v=[4.]*len(SOC),
                   r0_ohm=[.1]*len(SOC),r1_ohm=0.)
        trace=dict(time=t,current=i,ah=-t/3600,voltage=np.full(len(t),3.9),source_sha256='synthetic')
        report,_=evaluate(model,trace)
        self.assertLess(report['voltage_rmse_v'],1e-14)
        self.assertLess(report['counter_vs_current_max_error_ah'],1e-14)
        self.assertAlmostEqual(report['predicted_terminal_work_j'],-14040.)


if __name__=='__main__':unittest.main()
