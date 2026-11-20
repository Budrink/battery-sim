"""Continuous core/shell thermal histories for selected HG2 lifetime records.

Frozen normal-cycle heat law, full measured I/SOC/bath histories, no temperature
resets between cycles. Outputs retain source resolution; only visualization is
decimated. This provides thermal exposure, not a completed aging calibration.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .thermal_network import ThermalNetwork
from .thermal_series import EPOCH, digest
from .thermal_source import sources
from .thermal_status import publish


def replay(candidate, policy_path, pool_index, output, allow_bath_gaps=False):
    output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(candidate.read_text());policy=json.loads(policy_path.read_text())
    mesh=json.loads((Path(frozen['qualification'])/'base-cuda.json').read_text())
    coefficients=np.r_[frozen['sustained_resistance_25c_ohm'],frozen['entropy_mv_per_k']]
    pools={g:np.memmap(pool_index/f'{g}.f64',dtype=np.float64,mode='r').reshape(-1,2) for g in (25,40)}
    networks={g:ThermalNetwork(mesh,bath_scale=frozen['bath_h_w_per_m2_k'][str(g)]/100.,
                              contact_scale=frozen['contents_contact_scale']) for g in pools}
    reports={};displayed=[]
    publish(output,status='running',stage='Continuous lifetime thermal exposure; frozen cycle heat',cases=[],
            assessment='Full measured current/SOC/bath histories. No chemistry fit or state reset between cycles.')
    for meta in policy['cases']:
        cid=meta['id'];path=next(Path(p) for p in meta['inputs'] if 'cell_log_age_' in p)
        raw=np.loadtxt(path,delimiter=';',skiprows=1,usecols=(0,1,3,4,5,7))
        if not np.isfinite(raw).all() or np.any(np.diff(raw[:,0])!=30.):
            raise ValueError('Nonfinite or discontinuous 30s history: '+cid)
        t=raw[:,0]+EPOCH;pool=pools[meta['bath_target_c']]
        if t[0]<pool[0,0] or t[-1]>pool[-1,0]:
            raise ValueError('Bath coverage missing: '+cid)
        ix=np.searchsorted(pool[:,0],t).clip(1,len(pool)-1)
        gaps=pool[ix,0]-pool[ix-1,0]
        if np.max(gaps)>90. and not allow_bath_gaps:
            raise ValueError('Bath gaps exceed thermal input policy: '+cid)
        uncertain=gaps>90.
        # Retain an explicit one-hour recovery mask after each missing-boundary
        # interval. This does not turn interpolated temperatures into measurements.
        last_missing=-np.inf
        for j in range(len(t)):
            if uncertain[j]:last_missing=t[j]
            uncertain[j] |= t[j]-last_missing<=3600.
        bath=np.interp(t,pool[:,0],pool[:,1])+273.15
        measured=raw[:,3]+273.15
        inputs=dict(time_s=t-t[0],current_a=raw[:,2],soc_percent=raw[:,4],bath_k=bath)
        network=networks[meta['bath_target_c']]
        fields={k:np.empty(len(t)) for k in ('core_k','side_k','bottom_k','sensor_k')}
        state=np.full(len(network.capacity),measured[0]);max_ledger=0.;energy=dict(irreversible_j=0.,reversible_j=0.,boundary_out_j=0.)
        for start in range(0,len(t)-1,10000):
            end=min(len(t),start+10001);part={k:v[start:end] for k,v in inputs.items()}
            core_guess=part['bath_k']
            for iteration in range(12):
                basis=sources(part,core_guess);power=basis@coefficients
                predicted=network.replay_power(part['time_s'],power,part['bath_k'],state,projected=True)
                error=float(np.max(abs(predicted['core_k']-core_guess)))
                core_guess=predicted['core_k']
                if error<1e-6:break
            if error>=1e-6:
                raise ValueError('Lifetime core/source feedback did not converge: '+cid)
            predicted,ledger=network.replay_power(part['time_s'],power,part['bath_k'],state,projected=True,with_ledger=True)
            max_ledger=max(max_ledger,float(np.max(abs(ledger['residual_j']))))
            if max_ledger>1e-5 or np.max(core_guess)>373.15:
                raise ValueError('Intact thermal/energy domain exceeded: '+cid)
            state=predicted['final_temperature_k']
            for key in fields:fields[key][start:end]=predicted[key]
            energy['irreversible_j']+=float(np.trapz(basis[:,:6]@coefficients[:6],part['time_s']))
            energy['reversible_j']+=float(np.trapz(basis[:,6:]@coefficients[6:],part['time_s']))
            energy['boundary_out_j']+=float(ledger['boundary_out_j'][-1])
        error=fields['sensor_k']-measured;mask=(inputs['time_s']>=3600)&~uncertain
        reports[cid]=dict(split=meta['split'],rows=len(t),days=float((t[-1]-t[0])/86400),
                          rmse_k=float(np.sqrt(np.mean(error[mask]**2))),bias_k=float(np.mean(error[mask])),
                          max_abs_k=float(np.max(abs(error[mask]))),max_core_k=float(np.max(fields['core_k'])),
                          max_thermal_chunk_residual_j=max_ledger,energy=energy,
                          bath_gap_knots=int(np.count_nonzero(gaps>90)),
                          bath_gap_max_s=float(np.max(gaps)),uncertain_recovery_knots=int(uncertain.sum()),
                          bath_gap_policy='Explicit linear interpolation of missing boundary; +1h recovery masked from thermal scoring. Not full measured-boundary validation.',
                          source=str(path),source_sha256=digest(path))
        np.savez_compressed(output/(cid+'.npz'),**inputs,**fields,measured_k=measured,
                            absolute_timestamp_s=t,voltage_v=raw[:,1],efc=raw[:,5],uncertain_bath=uncertain)
        ids=np.unique(np.r_[np.linspace(0,len(t)-1,2000).astype(int),len(t)-1])
        displayed.append(dict(id=cid,description=f'{meta["split"]}: continuous {reports[cid]["days"]:.1f} days, frozen fresh heat model; no aging update',
            time_s=inputs['time_s'][ids].tolist(),current_a=inputs['current_a'][ids].tolist(),
            bath_c=(bath[ids]-273.15).tolist(),core_c=(fields['core_k'][ids]-273.15).tolist(),
            shell_side_c=(fields['side_k'][ids]-273.15).tolist(),shell_bottom_c=(fields['bottom_k'][ids]-273.15).tolist(),
            predicted_c=(fields['sensor_k'][ids]-273.15).tolist(),measured_c=(measured[ids]-273.15).tolist()))
        publish(output,status='running',stage='Continuous lifetime thermal exposure',cases=displayed,
                assessment=f'{len(reports)}/{len(policy["cases"])} full cell histories; latest {cid} RMSE {reports[cid]["rmse_k"]:.3f} K. Fresh heat law frozen, aging not yet fitted.')
        (output/'report.json').write_text(json.dumps(dict(cases=reports,calibration_complete=False),indent=2)+'\n')
        print(cid,reports[cid],flush=True)
    (output/'source-hashes.json').write_text(json.dumps({str(p):digest(p) for p in (candidate,policy_path,Path(__file__),
        Path(__file__).with_name('thermal_network.py'),pool_index/'25.json',pool_index/'40.json')},indent=2)+'\n')
    publish(output,status='lifetime thermal histories complete',stage='Frozen heat model, continuous measured inputs',
            cases=displayed,assessment='All nine histories calculated. Fresh heat model extrapolation is explicitly checked; aging fit still separate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','policy','pool_index','output'):p.add_argument(name,type=Path)
    p.add_argument('--allow-bath-gaps',action='store_true',help='Explicitly mark interpolated bath gaps and recovery intervals; not full measured-boundary validation')
    a=p.parse_args();replay(a.candidate,a.policy,a.pool_index,a.output,a.allow_bath_gaps)
