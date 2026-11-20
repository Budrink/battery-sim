"""Finite-volume contents exposure conditioned on measured surface history.

This is NOT a fit/validation of the measured shell curve: it is a boundary
observation for aging identification when the local oil temperature is unknown.
The steel's energy change and required exterior flux are retained explicitly.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .thermal_network import ThermalNetwork
from .thermal_series import digest
from .thermal_source import sources


def contents_network(mesh, contact):
    original=ThermalNetwork(mesh,contact_scale=contact)
    ids=np.flatnonzero(original.objects==original.names.index('HG2'))
    remap={int(old):new for new,old in enumerate(ids)}
    links=[]
    for e in original.effective_links:
        a,b=e['a'],e['b']
        if a not in remap and b not in remap:
            continue
        if a not in remap:a,b=b,a
        links.append(dict(a=remap[a],b=remap.get(b,-1),g_w_per_k=e['g_w_per_k'],series_resistance_k_per_w=0.))
    exported=dict(objects=[dict(id='HG2')],volumes=[dict(mesh['volumes'][i],object=0) for i in ids],
                  links=links,max_final_relative_conductance_change=0.)
    steel_capacity=float(original.capacity[original.objects!=0].sum())
    return ThermalNetwork(exported),steel_capacity


def reconstruct(source,candidate,output):
    output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(candidate.read_text())
    mesh=json.loads((Path(frozen['qualification'])/'base-cuda.json').read_text())
    n,steel_capacity=contents_network(mesh,frozen['contents_contact_scale'])
    parameters=np.r_[frozen['sustained_resistance_25c_ohm'],frozen['entropy_mv_per_k']]
    reports={}
    for path in sorted(source.glob('P*.npz')):
        original=dict(np.load(path));t=original['time_s'];shell=original['measured_k']
        core=np.empty(len(t));initial=np.full(len(n.capacity),shell[0]);max_error=0.;heat=0.;core_to_shell=0.
        for start in range(0,len(t)-1,10000):
            end=min(len(t),start+10001)
            part={k:original[k][start:end] for k in ('time_s','current_a','soc_percent','bath_k')}
            observed=shell[start:end];guess=observed
            for iteration in range(12):
                power=sources(part,guess)@parameters
                p=n.replay_power(part['time_s'],power,observed,initial,projected=True)
                change=float(np.max(abs(p['core_k']-guess)));guess=p['core_k']
                if change<1e-6:break
            if change>=1e-6:raise ValueError('Conditioned core failed to converge')
            p,ledger=n.replay_power(part['time_s'],power,observed,initial,projected=True,with_ledger=True)
            initial=p['final_temperature_k'];core[start:end]=p['core_k']
            max_error=max(max_error,float(np.max(abs(ledger['residual_j']))))
            if max_error>1e-5:raise ValueError('Conditioned core energy failure')
            heat+=float(ledger['source_heat_j'][-1]);core_to_shell+=float(ledger['boundary_out_j'][-1])
        shell_energy=steel_capacity*(shell[-1]-shell[0])
        reports[path.stem]=dict(rows=len(t),max_core_k=float(np.max(core)),source_heat_j=heat,
            core_to_shell_j=core_to_shell,observed_steel_energy_change_j=float(shell_energy),
            inferred_exterior_out_j=float(core_to_shell-shell_energy),max_core_energy_residual_j=max_error,
            status='Measured-surface-conditioned exposure; NOT shell prediction or independent validation',
            approximation='Combined side/bottom NTC prescribes uniform casing surface; finite internal conductivity/contact retained',
            temperature_law_limit='Fresh sustained resistance; 25/40 C pulse temperature ratio clamped outside domain. No claim of calibrated cold-fault electrochemistry.')
        np.savez_compressed(output/path.name,time_s=t,absolute_timestamp_s=original['absolute_timestamp_s'],
            current_a=original['current_a'],soc_percent=original['soc_percent'],core_k=core,
            observed_shell_k=shell,free_running_core_k=original['core_k'],uncertain_bath=original['uncertain_bath'])
        (output/'report.json').write_text(json.dumps(dict(cases=reports,calibration_complete=False),indent=2)+'\n')
        print(path.stem,reports[path.stem],flush=True)
    (output/'source-hashes.json').write_text(json.dumps({str(p):digest(p) for p in (candidate,Path(__file__),
        Path(__file__).with_name('thermal_network.py'),source/'source-hashes.json')},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','candidate','output'):p.add_argument(name,type=Path)
    a=p.parse_args();reconstruct(a.source,a.candidate,a.output)
