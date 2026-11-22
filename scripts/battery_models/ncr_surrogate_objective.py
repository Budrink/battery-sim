"""Actual first-repeat NCR objective for surrogate-guided coefficient search."""
import json
from pathlib import Path

import numpy as np

from .capacity_fit_loss import residual as capacity_residual
from .dynamic_aging_observation import Observation
from .mapped_inputs import MappedInputs
from .ncr_aging_split import training_allowed
from .ncr_calendar_quadrature import attach as calendar_attach
from .ncr_charge_excursions import attach
from .ncr_pulse_exposure import attach as pulse_attach
from .ncr_thermal_inputs import load
from .thermal_charge_diffusion import Circuit
from .thermal_maturation import Simulator
from .forcing_guard import NumericalQualificationError, check as check_forcing


class Objective:
    def __init__(self, profile, plan, directory):
        self.profile=profile;self.plan=plan
        if not (plan['chain_cutoff'] and plan['dynamic_voltage']):
            raise ValueError('Expected the existing direct voltage/own-cutoff objective')
        self.store=MappedInputs(directory)
        self.sim=Simulator(directory/'kernel',shared_calendar_feedback=profile['shared_calendar_feedback'],
            thermal_recovery=profile['thermal_recovery'],recombination_complement=profile.get('recombination_complement',False))
        self.observer=Observation(Circuit(directory/'electrical-kernel'),profile['dynamic_electrical'],
            profile['age_transport_law'],profile['dynamic_voltage_boundary'])
        inputs=Path(plan['inputs']);self.cases={}
        for cell in plan['fit']:
            case=attach(load(inputs,cell),Path(plan['excursions']),inputs)
            calendar_attach(case,Path(plan['calendar_quadrature']),inputs)
            pulse_attach(case,Path(plan['pulse_exposure']),inputs,profile['dynamic_electrical'])
            if not training_allowed(cell,case['role'],Path(plan['legacy_fit_plan']),Path(plan['fit_extension_plan'])):
                raise ValueError('Non-training experiment refused')
            self.observer.attach(case);self.cases[cell]=self.store.map(case)
        self.fine_cases={}
        guard=plan.get('numerical_guard')
        if guard:
            fine=Path(guard['inputs'])
            for cell in guard['cells']:
                case=attach(load(fine,cell),Path(guard['excursions']),fine)
                calendar_attach(case,Path(guard['calendar']),fine)
                pulse_attach(case,Path(guard['pulse']),fine,profile['dynamic_electrical'])
                self.observer.attach(case)
                if case['observations']!=self.cases[cell]['observations']:
                    raise ValueError('Fine/coarse observation identity mismatch')
                self.fine_cases[cell]=self.store.map(case)

    def numerical_check(self, p):
        return check_forcing(self.sim, self.observer, self.profile, self.cases,
                             self.fine_cases, p, capacity_grid_limit_ah=
                             self.plan.get('numerical_guard', {}).get('capacity_grid_limit_ah', .1))

    def __call__(self, parameters):
        p=np.asarray(parameters);residual=[];curves=[];errors=[];ledgers=[]
        if self.plan.get('freeze_fresh_capacity_scale') and p[6]!=self.profile['dynamic_electrical']['reference_capacity_ah']:
            raise ValueError('Search cannot reopen independently fixed fresh capacity')
        numerical_checks=self.numerical_check(p)
        for cell,c in self.cases.items():
            state=self.sim.history(p,c,self.profile)
            minimum=min(float(state[k].min()) for k in ('persistent','labile','available'))
            closure=float(np.max(abs(state['persistent']+state['labile']+state['available']-1)))
            if minimum < -1e-12 or closure>1e-12 or np.any(np.diff(state['persistent']) < -1e-12):
                raise ValueError('Finite-stock ledger failed')
            ledgers.append(dict(cell=cell,minimum_stock=minimum,closure=closure,
                persistent_end=float(state['persistent'][-1]),
                labile_end=float(state['labile'][-1]),
                available_end=float(state['available'][-1])))
            rows=c['observations']['rows']
            positions=np.searchsorted(c['edges'],[c['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in rows])
            coordinates=self.observer.coordinates(p,c,state,positions)
            indices=np.array([i for i,r in enumerate(rows) if r['repeat']==0])
            volts=np.concatenate([self.observer.voltage_residual(c,i,coordinates[i]) for i in indices])
            residual.extend(volts/self.plan['voltage_scale']/np.sqrt(len(indices)))
            capacity=np.array([self.observer.cutoff(c,i,coordinates[i])['capacity_ah'] for i in indices])
            measured=np.array([rows[i]['capacity_ah'] for i in indices]);error=capacity-measured
            residual.extend(capacity_residual(error,law=self.plan.get('capacity_loss','legacy'),
                tolerance_priority=self.plan['tolerance_priority']))
            errors.extend(error.tolist())
            curves.append(dict(id=cell+'/'+c['protocol']+'/first-repeat-exact',split='training; physical own cutoff',
                days=[float(c['edges'][positions[i]]) for i in indices],measured_capacity_ah=measured.tolist(),
                predicted_capacity_ah=capacity.tolist(),rmse_fraction=float(np.sqrt(np.mean(error**2))/measured[0])))
            if self.plan.get('standard_capacity_trend'):
                from .standard_capacity_trend import sample_state,curve
                selected,states=sample_state(c,state,c['edges'][positions[0]],c['edges'][positions[-1]])
                curves[-1].update(curve(self.observer,p,c,selected,states))
        residual=np.asarray(residual)
        if not np.isfinite(residual).all():raise ValueError('Nonfinite physical residual')
        return dict(score=float(np.linalg.norm(residual)),curves=curves,ledgers=ledgers,numerical_checks=numerical_checks,
            rmse_ah=float(np.sqrt(np.mean(np.square(errors)))),max_abs_ah=float(np.max(np.abs(errors))),
            within_0_1ah=int(np.count_nonzero(np.abs(errors)<=.1)),points=len(errors))
