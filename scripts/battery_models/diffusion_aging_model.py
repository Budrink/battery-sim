"""Reusable frozen NCR aging model, independent of search and GUI.

This is an offline conditional model: replay measured load, then predict a
CC discharge given initial rest voltage and measured temperature. It does
not implement a continuous lifetime charge/energy ledger or native FSRI.
"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .charge_diffusion import initial_occupancy, cutoff_batch
from .diffusion_aging_observation import coordinate, from_frozen
from .maturation import Simulator


def read_profile(path):
    profile=json.loads(Path(path).read_text())
    if profile.get('format_version')!=1 or profile.get('model_id')!='panasonic-ncr18650b' or profile.get('component')!='maturation_with_conditional_diffusion_cutoff':
        raise ValueError('Unsupported model profile')
    reference=profile['reference']
    frozen=dict(parameters=profile['parameters'],common=profile['electrical_common'],
        tau_reference_s=reference['tau_s'],r_reference_ohm=reference['r_ohm'],
        thermal_reference_coordinate=reference['inverse_temperature_coordinate'],
        initial_transport=profile['initial_transport'],thermal_transport=profile.get('thermal_transport',True),
        thermal_additive=profile['thermal_additive'],generation_power=profile['generation_power'],
        shared_damage_transport=profile.get('shared_damage_transport',False))
    return frozen,profile


class FrozenDiffusionAging:
    def __init__(self,frozen,kernel_directory):
        self.frozen=deepcopy(frozen)
        self.common=self.frozen['common']
        if self.common.get('fast_tau_s',3.)!=3.:
            raise ValueError('This qualified cutoff model requires the 3-second fast branch')
        # Validate observation parameters before compiling or replaying data.
        from_frozen(self.frozen,0.,0.,initial_tau_s=self.frozen['tau_reference_s'],
            initial_r_ohm=self.frozen['r_reference_ohm'],temperature_c=25.,initial_temperature_c=25.)
        self.simulator=Simulator(kernel_directory,recovery_power=2.,load_per_surviving=True,
            generation_power=self.frozen.get('generation_power',2.))
        original=self.simulator.exposure
        self.simulator.exposure=lambda case,beta:original(case,beta)*case['_exposure_multiplier']

    def history(self,case,*,initial_tau_s,initial_temperature_c,subdivisions=1):
        """Fresh initial stocks at first logged sample, all prehistory retained.

        case contains edges (days), positive charge/voltage histograms and
        moments, normalized by 3.25Ah*1000. Input arrays remain unchanged.
        """
        p=self.frozen['parameters'];multiplier=1.
        if self.frozen.get('initial_transport'):
            if not np.isfinite(initial_tau_s) or initial_tau_s<=0:raise ValueError('Positive initial tau required')
            ratio=initial_tau_s/self.frozen['tau_reference_s']
            if self.frozen.get('thermal_transport'):
                x0=coordinate(initial_temperature_c)-self.frozen['thermal_reference_coordinate']
                ratio*=np.exp(-p[13]*x0)
            multiplier=float(ratio**p[12])
        if not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Invalid exposure multiplier')
        inputs=dict(case,_exposure_multiplier=multiplier)
        inputs.setdefault('positions',np.array([0,len(case['edges'])-1]))
        result=self.simulator(p[:6],inputs,subdivisions=subdivisions)
        result['exposure_multiplier']=multiplier
        return result

    def discharge(self,persistent,labile,*,initial_tau_s,initial_r_ohm,
                  initial_temperature_c,temperature_c,current_a,initial_voltage_v):
        par=from_frozen(self.frozen,persistent,labile,initial_tau_s=initial_tau_s,
            initial_r_ohm=initial_r_ohm,temperature_c=temperature_c,initial_temperature_c=initial_temperature_c)
        voltages=np.asarray(initial_voltage_v,dtype=float)
        soc=np.array([initial_occupancy(v,self.common['ocv_parameters']) for v in voltages.ravel()]).reshape(voltages.shape)
        result=cutoff_batch(current_a,soc,par[...,0],self.common['surface_fraction'],
            np.exp(par[...,1]),np.exp(par[...,2]),self.common['fast_r_ohm'],self.common['ocv_parameters'])
        result['parameters']=par
        return result
