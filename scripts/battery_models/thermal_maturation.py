"""Temperature/calendar extension of the inherited finite-stock aging law.

A=1-P-L; all generation A->L, fixation L->P, recovery L->A.
No division by vanishing surviving stock; no heat or charge refund.
Parameters0..14 retain r12 meaning;15 log calendar coefficient,16 calendar
voltage slope,17 calendar activation coordinate,18 cycling activation.
"""
import ctypes
from collections import OrderedDict
import weakref
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from .reversible_aging_pair import weighted_exposure
from .diffusion_aging_observation import coordinate, from_frozen
from .charge_diffusion import cutoff_batch, initial_occupancy
from .ncr_charge_excursions import exposure as joint_exposure


class IntegrationLimitError(ValueError):
    """A trial could not be resolved at the unchanged integration tolerance."""
    def __init__(self,code):
        self.code=int(code)
        super().__init__(f"Thermal maturation integration limit: {code}")


class Simulator:
    def __init__(self, folder, shared_calendar_feedback=False, age_structured=None, thermal_recovery=False, initial_reference_boundary=False,recombination_complement=False):
        self.shared_calendar_feedback=bool(shared_calendar_feedback)
        self.age_structured=age_structured
        self.thermal_recovery=bool(thermal_recovery)
        self.initial_reference_boundary=bool(initial_reference_boundary)
        self.recombination_complement=bool(recombination_complement)
        self.forcing_cache=OrderedDict()
        self.forcing_arithmetic='legacy'
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_name('thermal_maturation_kernel.cpp');copied=folder/source.name
        copied.write_bytes(source.read_bytes());library=folder/'thermal_maturation.so'
        helper=source.with_name('age_structured_kernel.inc');(folder/helper.name).write_bytes(helper.read_bytes())
        build=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (folder/'build.log').write_text(build.stdout+build.stderr);build.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()));self.run=self.library.thermal_maturation_history
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,pointer,pointer,ctypes.c_double,pointer,pointer]
        self.run.restype=ctypes.c_int
        self.structured=self.library.thermal_age_structured_history
        self.structured.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,pointer,ctypes.c_double,pointer,pointer,pointer]
        self.structured.restype=ctypes.c_int

    def joint_forcing(self,case,name,coefficients):
        key=(id(case['edges']),name,*map(float,coefficients))
        stored=self.forcing_cache.get(key)
        if stored is None or stored[0]() is not case['edges']:
            self.forcing_cache[key]=(weakref.ref(case['edges']),self.exposure(case[name],coefficients,len(case['dt'])))
            if len(self.forcing_cache)>256:self.forcing_cache.popitem(last=False)
        self.forcing_cache.move_to_end(key)
        return self.forcing_cache[key][1]

    def exposure(self,joint,coefficients,n):
        if self.forcing_arithmetic=='float64-moments-v1':
            from .joint_exposure_derivative import evaluate
            return evaluate(joint,coefficients,n)
        return joint_exposure(joint,coefficients,n)

    def history(self,p,case,frozen,tolerance=1e-8):
        p=np.asarray(p)
        arithmetic=frozen.get('forcing_arithmetic','legacy')
        if arithmetic not in ('legacy','float64-moments-v1'):raise ValueError('Unknown forcing arithmetic')
        if arithmetic!=self.forcing_arithmetic:
            self.forcing_cache.clear();self.forcing_arithmetic=arithmetic
        for feature in ('joint','calendar_joint'):
            metadata=case.get(feature+'_metadata',{})
            actual=metadata.get('potential_law','terminal')
            if actual!=frozen.get('forcing_potential','terminal'):
                raise ValueError('Aging potential boundary differs from profile')
            if actual!='terminal' and metadata.get('electrical_sha256')!=frozen.get('forcing_electrical_sha256'):
                raise ValueError('Aging potential electrical identity differs from profile')
        if bool(frozen.get('thermal_recovery',False))!=self.thermal_recovery:
            raise ValueError('Profile and simulator thermal recovery differ')
        if bool(frozen.get('recombination_complement',False))!=self.recombination_complement:
            raise ValueError('Profile and simulator recombination law differ')
        if self.recombination_complement and len(p)>25 and p[25]!=0:
            raise ValueError('Complementary recombination is not qualified with voltage fixation')
        if bool(frozen.get('initial_reference_boundary',False))!=self.initial_reference_boundary:
            raise ValueError('Profile and simulator initial age boundary differ')
        if self.thermal_recovery and len(p)>25 and p[25]!=0:
            raise ValueError('Common thermal recovery cannot reuse a voltage fixation factor')
        if len(p)>20 and p[20]!=0 and 'joint' not in case:
            raise ValueError('Charge-excursion law requires joint measured forcing')
        dt=case['dt'];initial=case['initial'];temp=case['repeat_rows'][0]['first_temperature_c']
        ratio=case.get('initial_transport_ratio')
        if ratio is None:
            ratio=initial['tau_s']/frozen['tau_reference_s']*np.exp(-p[13]*(coordinate(temp)-frozen['thermal_reference_coordinate']))
        current_power=float(p[29]) if len(p)>29 else 0.
        separate_cold=bool(frozen.get('separate_cold_current',False))
        pulse=bool(frozen.get('pulse_exposure',False))
        independent_recovery=bool(frozen.get('independent_recovery_activation',False))
        if independent_recovery and (not self.thermal_recovery or 'calendar_joint' not in case):
            raise ValueError('Independent recovery activation requires thermal recovery and joint measured forcing')
        if frozen.get('warm_pulse',False) and not pulse:raise ValueError('Warm pulse response requires pulse forcing')
        expected=35 if independent_recovery else (34 if separate_cold else (33 if pulse else min(len(p),32)))
        if (len(p)!=expected or ((separate_cold or independent_recovery) and not pulse and p[32]!=0.)
                or (independent_recovery and not separate_cold and p[33]!=0.)):
            raise ValueError('Profile, extended coefficients and pulse forcing differ')
        cold_current=float(p[33]) if separate_cold else current_power
        if len(p)>29 and ('joint' not in case or case['joint']['mean'].shape[1]!=4):
            raise ValueError('Current-dependent aging requires measured four-dimensional forcing')
        key=(id(case['edges']),float(p[3]),float(p[18]),float(p[20]) if len(p)>20 else 0.,'joint' in case,current_power)
        stored=self.forcing_cache.get(key)
        if stored is None or stored[0]() is not case['edges']:
            if 'joint' in case:
                forcing=self.exposure(case['joint'],[p[3],p[20] if len(p)>20 else 0.,p[18],current_power],len(dt))
            else:
                forcing=weighted_exposure(case,p[3])*np.exp(p[18]*case['charge_temperature_coordinate'])
            self.forcing_cache[key]=(weakref.ref(case['edges']),forcing)
            if len(self.forcing_cache)>256:self.forcing_cache.popitem(last=False)
        self.forcing_cache.move_to_end(key)
        forcing=self.forcing_cache[key][1]
        if len(p)>28:
            if 'joint' not in case:raise ValueError('Two-temperature cycling requires joint measured forcing')
            cold_key=(id(case['edges']),float(p[3]),float(-p[28]),float(p[20]),True,cold_current)
            stored=self.forcing_cache.get(cold_key)
            if stored is None or stored[0]() is not case['edges']:
                self.forcing_cache[cold_key]=(weakref.ref(case['edges']),self.exposure(case['joint'],[p[3],p[20],-p[28],cold_current],len(dt)))
                if len(self.forcing_cache)>256:self.forcing_cache.popitem(last=False)
            cold=self.forcing_cache[cold_key][1];weight=np.exp(p[27])
            forcing=(forcing+weight*cold)/(1+weight)
        if pulse!=('pulse_joint' in case):
            raise ValueError('Profile, coefficients and measured pulse forcing differ')
        if pulse:
            if case.get('pulse_metadata',{}).get('potential_law','terminal')!=frozen.get('pulse_potential','terminal'):raise ValueError('Pulse potential differs from profile')
            for key,default in (('clock','reference-transport'),('threshold_a',0.)):
                if case.get('pulse_metadata',{}).get(key,default)!=frozen.get('pulse_'+key,default):raise ValueError('Pulse clock/threshold differs from profile')
            depth=bool(frozen.get('pulse_charge_depth',False))
            loaded=bool(frozen.get('pulse_discharge_loaded',False))
            if loaded!=(case['pulse_joint']['mean'].shape[1]==4):raise ValueError('Pulse loaded-current law differs from forcing')
            if depth!=(case['pulse_joint']['mean'].shape[1]>=3):raise ValueError('Pulse charge-depth law differs from forcing')
            extra=[p[20]] if depth else []
            if loaded:extra.append(p[29])
            warm=self.joint_forcing(case,'pulse_joint',[p[3],p[18],*extra])
            response=warm
            if not frozen.get('warm_pulse',False):
                cold=self.joint_forcing(case,'pulse_joint',[p[3],-p[28],*extra])
                response=(warm+np.exp(p[27])*cold)/(1+np.exp(p[27]))
            forcing=forcing+np.exp(p[32])*response
        q=forcing*ratio**p[12]
        if bool(frozen.get('calendar_quadrature',False))!=('calendar_joint' in case):
            raise ValueError('Profile and measured calendar quadrature differ')
        if 'calendar_joint' in case:
            calendar=np.exp(p[15])*self.joint_forcing(case,'calendar_joint',[p[16],p[17]])
            beta=p[25] if len(p)>25 else 0.
            fixation=np.exp(-.3*beta)*self.joint_forcing(case,'calendar_joint',[beta,p[19] if len(p)>19 else 0.])/dt
            recovery=self.joint_forcing(case,'calendar_joint',[0.,p[34]])/dt if independent_recovery else None
            return self.integrate_history(p,case,q,calendar,fixation,tolerance,recovery_multiplier=recovery)
        z,x,z2,x2,zx=case['calendar_moments']
        variance=p[16]**2*(z2-z*z)+p[17]**2*(x2-x*x)+2*p[16]*p[17]*(zx-z*x)
        if np.min(variance)<-1e-6:raise ValueError('Invalid forcing moments')
        # PSD roundoff only: cumulative moment subtraction on subsecond bins.
        variance=np.maximum(variance,0.)
        calendar=dt*np.exp(p[15]+p[16]*z+p[17]*x)*(1+.5*variance)
        fixation=np.exp((p[19] if len(p)>19 else 0.)*x+(p[25] if len(p)>25 else 0.)*(z-.3))
        return self.integrate_history(p,case,q,calendar,fixation,tolerance)

    def integrate_history(self,p,case,charge,calendar,fixation,tolerance,recovery_multiplier=None):
        start=0
        if self.initial_reference_boundary:
            boundary=case['repeat_rows'][0]['first_day']
            start=int(np.searchsorted(case['edges'],boundary))
            if start>=len(case['edges']) or case['edges'][start]!=boundary:
                raise ValueError('Initial reference must be an exact existing input edge')
        result=self.integrate(p,case['dt'][start:],charge[start:],calendar[start:],
                              tolerance,fixation_multiplier=fixation[start:],
                              recovery_multiplier=None if recovery_multiplier is None else recovery_multiplier[start:])
        # These are incremental stocks relative to the measured initial
        # characterization. Earlier conditioning is included in that boundary,
        # not simulated a second time. Keep original times and all raw inputs.
        if start:
            result={key:np.r_[np.full(start,1. if key=='available' else 0.),value]
                    for key,value in result.items()}
        return result

    def integrate(self,p,dt,charge,calendar,tolerance=1e-8,fixation_multiplier=None,recovery_multiplier=None):
        if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Positive finite integration tolerance required')
        dt,charge,calendar=(np.ascontiguousarray(a,dtype=float) for a in (dt,charge,calendar))
        if dt.ndim!=1 or charge.shape!=dt.shape or calendar.shape!=dt.shape or np.any(dt<=0) or np.any(charge<0) or np.any(calendar<0) or not all(np.isfinite(a).all() for a in (dt,charge,calendar)):
            raise ValueError('Invalid forcing')
        fixation_multiplier=np.ones_like(dt) if fixation_multiplier is None else np.ascontiguousarray(fixation_multiplier,dtype=float)
        if fixation_multiplier.shape!=dt.shape or np.any(fixation_multiplier<=0) or not np.isfinite(fixation_multiplier).all():raise ValueError('Invalid fixation rate')
        if recovery_multiplier is not None and (not self.thermal_recovery or self.age_structured):
            raise ValueError('Independent recovery clock requires two-state thermal recovery')
        recovery_multiplier=fixation_multiplier if recovery_multiplier is None else np.ascontiguousarray(recovery_multiplier,dtype=float)
        if recovery_multiplier.shape!=dt.shape or np.any(recovery_multiplier<=0) or not np.isfinite(recovery_multiplier).all():raise ValueError('Invalid recovery rate')
        co=np.array([*np.exp(p[:3]),expit(p[4]),np.exp(-p[5]),float(p[22]) if len(p)>22 else 2.,0.,float(p[31]) if len(p)>31 else 2.,float(self.shared_calendar_feedback),float(p[23]) if len(p)>23 else 1.,np.exp(p[24]) if len(p)>24 else 1.])
        if co[7]<1.:raise ValueError('Structural feedback exponent must be at least one')
        if not np.isfinite(co).all() or np.any(co<0) or np.any(co[[0,2,4]]<=0):raise ValueError('Invalid coefficients')
        persistent=np.empty(len(dt)+1);labile=np.empty_like(persistent)
        if self.age_structured is True or (self.age_structured is None and len(p)==27):
            if self.recombination_complement:raise ValueError('Complementary recombination requires two-state law')
            if self.thermal_recovery:raise ValueError('Thermal recovery not implemented for committed-precursor branch')
            if len(p)>31:raise ValueError('Free feedback exponent not qualified for committed-precursor branch')
            co=np.r_[co,np.exp(-p[26])];young=np.empty_like(persistent);old=np.empty_like(persistent)
            code=self.structured(len(dt),dt,charge,calendar,fixation_multiplier,co,tolerance,persistent,young,old)
            if code:raise ValueError(f'Age-structured integration failed: {code}')
            return dict(persistent=persistent,labile=young+old,available=1-persistent-young-old,young=young,mature=old)
        co=np.r_[co,float(self.thermal_recovery),float(self.recombination_complement)]
        code=self.run(len(dt),dt,charge,calendar,fixation_multiplier,recovery_multiplier,co,tolerance,persistent,labile)
        if code in (3,4):raise IntegrationLimitError(code)
        if code:raise ValueError(f'Thermal maturation integration failed: {code}')
        return dict(persistent=persistent,labile=labile,available=1-persistent-labile)


def observe(p,case,frozen,state,*,endpoint_state=False):
    rows=case['observations']['rows']
    positions=np.searchsorted(case['edges'],[case['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in rows])
    if 'dynamic_observer' in case:
        return case['dynamic_observer'].observe(p,case,state,positions,endpoint_state)
    current=np.array([r['current_a'] for r in rows])
    if 'initial_soc' not in case:case['initial_soc']=np.array([initial_occupancy(r['initial_voltage_v'],frozen['common']['ocv_parameters']) for r in rows])
    f=dict(frozen,parameters=p[:15])
    if len(p)>21:f['labile_resistance_coefficient']=float(p[21])
    indices=np.arange(len(rows)) if endpoint_state else positions
    par=from_frozen(f,state['persistent'][indices],state['labile'][indices],initial_tau_s=case['initial']['tau_s'],
        initial_r_ohm=case['initial']['r_ohm'],initial_temperature_c=case['repeat_rows'][0]['first_temperature_c'],temperature_c=[r['temperature_c'] for r in rows])
    common=frozen['common']
    result=cutoff_batch(current,case['initial_soc'],par[:,0],common['surface_fraction'],np.exp(par[:,1]),np.exp(par[:,2]),common['fast_r_ohm'],common['ocv_parameters'])
    result.update(parameters=par,positions=positions)
    return result
