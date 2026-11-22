"""Bridge finite persistent/labile aging to the measured-temperature circuit.

Initial electrical coordinates are measured once. Aging coefficients remain
shared; no reference-by-reference coordinates enter a lifetime prediction.
"""
from collections import OrderedDict

import numpy as np

from .ncr_diffusion_data import load
from .ncr_thermal_inputs import BASE
from .dynamic_charge_observation import discharge, predict as predict_voltage
from .ncr_diffusion_fit import residual as voltage_residual


class DepletedTransportError(ValueError):
    """An optimizer proposal reached the explicitly unsupported A=0 limit."""


class Observation:
    def __init__(self, circuit, electrical, age_transport_law='exponential', voltage_boundary='forced-source'):
        self.circuit=circuit
        self.electrical=dict(electrical,additive_age_transport=True)
        self.cache=OrderedDict()
        self.cache_limit=512
        if age_transport_law not in ('exponential','linear','depletion'):raise ValueError('Unknown age transport law')
        self.age_transport_law=age_transport_law
        if voltage_boundary not in ('forced-source','own-cutoff','own-cutoff-overlap'):raise ValueError('Unknown voltage observation boundary')
        self.voltage_boundary=voltage_boundary

    def attach(self, case):
        cell=case['cell'];refusals=[]
        rows=load(cell,metadata_path=BASE/cell/'metadata.json',repeats=(0,1),
                  boundary_refusals=refusals,temperature_history=True)
        lookup={(r['test'],r['repeat']):r for r in rows}
        original=case['observations']['rows']
        retained=[r for r in original if (r['test'],r['repeat']) in lookup]
        missing=[dict(test=r['test'],repeat=r['repeat']) for r in original if r not in retained]
        case['observations']=dict(case['observations'],rows=retained)
        case['dynamic_rows']=[lookup[(r['test'],r['repeat'])] for r in retained]
        case['dynamic_refusals']=dict(boundary=refusals,excluded_observations=missing)
        fresh=self.electrical['cells'][cell]
        median_tau=self.electrical.get('reference_tau_25_s',np.median([c['tau_25_s'] for c in self.electrical['cells'].values()]))
        case['initial_transport_ratio']=fresh['tau_25_s']/median_tau
        case['dynamic_observer']=self
        return case

    def coordinates(self,p,case,state,positions,endpoint_state=False):
        indices=np.arange(len(positions)) if endpoint_state else positions
        pp=state['persistent'][indices];ll=state['labile'][indices]
        fresh=self.electrical['cells'][case['cell']]
        median_q=self.electrical.get('reference_capacity_ah',np.median([c['capacity_ah'] for c in self.electrical['cells'].values()]))
        labile_capacity=p[30] if len(p)>30 else 0.
        if not 0.<=labile_capacity<=1.:raise ValueError('Recoverable capacity fraction must lie in [0,1]')
        # Reversible blocking can withhold active capacity as well as impede
        # transport. It releases capacity on recovery, not new stored charge;
        # each reference discharge starts from its preceding full charge.
        q=p[6]*fresh['capacity_ah']/median_q*(1-pp-labile_capacity*ll)
        if 'mature' in state:
            # Committed structural damage impedes transport before all of its
            # capacity is permanently lost. Young defects can still recover.
            pp=pp+state['mature'][indices]
            ll=state['young'][indices]
        transform=np.expm1 if self.age_transport_law=='exponential' else lambda value:value
        if self.age_transport_law=='depletion':
            available=1-pp-ll
            if np.any(available<=0):raise DepletedTransportError('No remaining transport fraction; depleted limit requires separate event handling')
            # Effective path impairment grows as connected material vanishes.
            # Same damage stocks and four transport slopes; no extra reservoir,
            # coefficient, charge refund or per-cell correction.
            transform=lambda value:value/available
        tau=fresh['tau_25_s']+np.exp(p[7])*transform(p[9]*pp+p[10]*ll)
        resistance=fresh['r_25_ohm']+np.exp(p[8])*transform(p[11]*pp+(p[21] if len(p)>21 else p[11])*ll)
        return np.stack([q,np.log(tau),np.log(resistance)],axis=-1)

    def cutoff(self,case,index,parameters):
        row=case['dynamic_rows'][index]
        key=(case['cell'],row['test'],row['repeat'],*parameters)
        if key not in self.cache:
            self.cache[key]=discharge(self.circuit,row,parameters,self.electrical)
            if len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        event=self.cache[key]
        if not event['valid_domain']:raise ValueError('Lifetime prediction depleted a charge reservoir before cutoff')
        return event

    def voltage_residual(self,case,index,parameters):
        """Versioned source-forced or model-controlled voltage observation."""
        row=case['dynamic_rows'][index]
        if self.voltage_boundary!='forced-source':
            from .controlled_voltage import predict,integrated_residual
            result=predict(self.circuit,row,parameters,self.electrical,
                           event=self.cutoff(case,index,parameters))
            return integrated_residual(row,result,phase_overlap=self.voltage_boundary=='own-cutoff-overlap')
        volts,violation,_=predict_voltage(self.circuit,row,parameters,self.electrical)
        return voltage_residual(row,volts,violation)

    def audit_controlled_voltage(self,case,coordinates):
        from .controlled_voltage import predict,integrated_residual
        result=[]
        for index,(row,parameters) in enumerate(zip(case['dynamic_rows'],coordinates)):
            replay=predict(self.circuit,row,parameters,self.electrical,
                           event=self.cutoff(case,index,parameters))
            error=replay['voltage']-row['voltage']
            source_rest=row['full_time'][np.searchsorted(row['full_time'],row['duration_s'],side='right')]
            end=row['full_time'][row['selected'][-1]]
            result.append(dict(test=row['test'],repeat=row['repeat'],
                loaded_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),
                rest_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2))),
                cutoff_s=replay['event']['seconds'],source_cutoff_s=row['duration_s'],
                charge_ledger_error_ah=replay['charge_ledger_error_ah'],
                minimum_charge_fraction=replay['minimum_charge_fraction'],
                maximum_charge_fraction=replay['maximum_charge_fraction'],scope=replay['scope']))
            result[-1].update(full_bin_l2_v=float(np.linalg.norm(integrated_residual(row,replay))),
                overlap_bin_l2_v=float(np.linalg.norm(integrated_residual(row,replay,phase_overlap=True))),
                common_loaded_fraction=min(replay['event']['seconds']/row['duration_s'],1.),
                common_rest_fraction=max(0.,end-max(replay['event']['seconds'],source_rest))/(end-source_rest))
        return result

    def audit_voltage(self,case,coordinates):
        result=[]
        for row,parameters in zip(case['dynamic_rows'],coordinates):
            volts,violation,_=predict_voltage(self.circuit,row,parameters,self.electrical)
            error=volts-row['voltage']
            result.append(dict(test=row['test'],repeat=row['repeat'],
                loaded_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),
                rest_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2))),
                forced_source_domain_violation=float(max(abs(violation))),
                scope='Forced source CC/rest; separate from own-cutoff physical trajectory'))
        return result

    def observe(self,p,case,state,positions,endpoint_state=False):
        coordinates=self.coordinates(p,case,state,positions,endpoint_state)
        events=[self.cutoff(case,index,par) for index,par in enumerate(coordinates)]
        return dict(parameters=coordinates,positions=positions,
                    capacity_ah=np.array([r['capacity_ah'] for r in events]),
                    event=np.array([r['event'] for r in events]))
