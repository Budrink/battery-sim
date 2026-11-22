"""Two-protocol state-dependent aging screen, with frozen other-cell checks.

Uses the existing single-damage concept; capacity/healthy-stock equivalence is
an explicit observation hypothesis, not microscopic R1 identification. Native
physics and previously qualified profiles are never modified.
"""
import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix

from .ncr18650b import counter_throughput
from .ncr_two_rate_campaign import predict as old_predict
from .sources import digest, save

BASE = Path('data/calibration/model-ncr-all-protocols-20261120-r3')
CELLS = [('L217', '2_117', 'fit'), ('L224', '2_079', 'fit'),
         ('L217', '2_118', 'development_check'), ('L224', '2_081', 'development_check')]


class SparseHistogram:
    """Accumulate each source test sparsely; memory follows observations."""
    def __init__(self, shape):
        self.shape=shape
        self.parts=[]

    def add(self, rows, columns, values):
        part=coo_matrix((values,(rows,columns)),shape=self.shape).tocsr()
        part.eliminate_zeros()
        self.parts.append(part.tocoo())

    def finish(self):
        if not self.parts:return csr_matrix(self.shape)
        parts=self.parts
        result=coo_matrix((np.concatenate([p.data for p in parts]),
                           (np.concatenate([p.row for p in parts]),
                            np.concatenate([p.col for p in parts]))),shape=self.shape).tocsr()
        self.parts=[]
        return result


def add_histogram(target, rows, columns, values):
    if isinstance(target,SparseHistogram):target.add(rows,columns,values)
    else:np.add.at(target,(rows,columns),values)


def extract(protocol, cell, role, output, bin_days=.5, voltage_bin=.025,
            include_prefix=False, include_discharge=False,voltage_moments=False,extra_days=(),sparse=False,
            source_path=None,voltage_lower_v=None,voltage_upper_v=4.6):
    source = Path(source_path) if source_path else BASE / protocol / 'sources' / (cell + '.json')
    data = json.loads(source.read_text())
    # Check published split BEFORE opening raw observations; never open finals.
    policy = json.loads(Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json').read_text())
    declared = next(r for r in policy['files'] if r['physical_cell'] == cell)
    if declared['role'] == 'final_validation':
        raise ValueError('Sealed physical cell')
    raw = Path(data['source'])
    if digest(raw) != data['source_sha256']:
        raise ValueError('Raw source changed')
    refs = data['references']
    start, end = refs[0]['absolute_day'], refs[-1]['absolute_day']
    history_start=start
    if include_prefix:
        with h5py.File(raw,'r') as f:
            history_start=min(float(r['startdatetime']) for r in f['info'][:])
    days = np.array([r['absolute_day'] - start for r in refs])
    # Exact reference boundaries, plus small bins in ORIGINAL physical time.
    extra=np.asarray(extra_days,dtype=float)
    if not np.all(np.isfinite(extra)) or np.any(extra<history_start-start) or np.any(extra>end-start):
        raise ValueError('Extra input boundaries must lie inside original source history')
    edges = np.unique(np.r_[np.arange(history_start-start, end-start, bin_days), days,extra])
    # Absolute-load histories also contain brief discharge sag below2V.
    # Keep these increments instead of clipping voltage or deleting samples.
    lower=(1. if include_discharge else 2.) if voltage_lower_v is None else float(voltage_lower_v)
    upper=float(voltage_upper_v)
    if not math.isfinite(lower) or not math.isfinite(upper) or lower>=upper:
        raise ValueError('Invalid histogram voltage bounds')
    v_edges = np.arange(lower, upper+.00001, voltage_bin)
    shape=(len(edges)-1,len(v_edges)-1)
    allocate=lambda:SparseHistogram(shape) if sparse else np.zeros(shape)
    dose=allocate();absolute_dose=allocate()
    moments={name:allocate() for name in ('positive_m1','positive_m2','absolute_m1','absolute_m2')} if voltage_moments else {}
    audits = []
    with h5py.File(raw, 'r') as f:
        for row in sorted(f['info'][:], key=lambda r: (float(r['startdatetime']), int(r['idtest']))):
            ident = int(row['idtest'])
            g = f['tests'][f'test_{ident:04}']
            t = g['test_time'][:].astype(float)
            absolute = float(row['startdatetime']) + t / 86400
            if absolute[-1] <= history_start or absolute[0] > end:
                continue
            if np.any(np.diff(t) < -.1):
                raise ValueError('Invalid source clock within replay')
            q, _, _ = counter_throughput(g['chargecap'][:])
            dq = np.diff(q, prepend=0.)
            v = g['voltage'][:].astype(float)
            temp = g['temperature'][:].astype(float)
            active = (absolute > history_start) & (absolute <= end) & (dq > 0)
            if not np.all(np.isfinite(v[active])) or not np.all(np.isfinite(temp[active])):
                raise ValueError('Nonfinite load observations')
            if np.any((v[active] < v_edges[0]) | (v[active] >= v_edges[-1])):
                raise ValueError('Charge voltage outside histogram; do not clip')
            # Counter increments at the right logged endpoint, exactly as the
            # retained capacity adapter; no interpolation of capacity targets.
            bi = np.searchsorted(edges, absolute[active]-start, side='left')-1
            vi = np.searchsorted(v_edges, v[active], side='right')-1
            add_histogram(dose,bi,vi,dq[active]/3.25/1000.)
            if voltage_moments:
                dv=v[active]-(v_edges[vi]+v_edges[vi+1])/2
                for order in (1,2):add_histogram(moments[f'positive_m{order}'],bi,vi,dq[active]/3250*dv**order)
            if include_discharge:
                qnegative,_,_=counter_throughput(g['dischargecap'][:])
                total=dq+np.diff(qnegative,prepend=0.)
                selected=(absolute>history_start)&(absolute<=end)&(total>0)
                if not np.all(np.isfinite(v[selected])) or np.any((v[selected]<v_edges[0])|(v[selected]>=v_edges[-1])):
                    raise ValueError('Invalid voltage for absolute-charge exposure')
                ti=np.searchsorted(edges,absolute[selected]-start,side='left')-1
                vv=np.searchsorted(v_edges,v[selected],side='right')-1
                add_histogram(absolute_dose,ti,vv,total[selected]/3.25/1000.)
                if voltage_moments:
                    dv=v[selected]-(v_edges[vv]+v_edges[vv+1])/2
                    for order in (1,2):add_histogram(moments[f'absolute_m{order}'],ti,vv,total[selected]/3250*dv**order)
            if active.any():
                audits.append(dict(test=ident, label=row['expname'].decode(),
                    charge_ah=float(dq[active].sum()),
                    voltage_charge_mean_v=float(np.average(v[active], weights=dq[active])),
                    shell_charge_mean_c=float(np.average(temp[active], weights=dq[active]))))
    if sparse:
        dose=dose.finish();absolute_dose=absolute_dose.finish()
        moments={k:v.finish() for k,v in moments.items()}
    positions = np.searchsorted(edges, days)
    reconstructed = np.r_[0., np.cumsum(np.asarray(dose.sum(axis=1)).ravel())][positions]*1000
    reconstructed-=reconstructed[0]
    retained = np.array([r['positive_nominal_charges'] for r in refs])
    discrepancy = float(np.max(np.abs(reconstructed-retained)))
    if discrepancy > .001:
        raise ValueError(f'Exposure disagrees with retained source: {cell} {discrepancy}')
    y = np.array([r['capacity_ah'] for r in refs])
    retained_path = BASE/protocol/'frozen-candidate.json' if source_path is None else None
    if retained_path:
        old=json.loads(retained_path.read_text())
        baseline=old_predict(old['parameters'],retained/1000,old['family'])*y[0]
    histograms=dict(dose=dose,absolute_dose=absolute_dose,**moments)
    payload={}
    for key,value in histograms.items():
        if sparse:
            payload.update({key+'_'+field:getattr(value,field) for field in ('data','indices','indptr')})
            payload[key+'_shape']=np.array(value.shape)
        else:payload[key]=value
    if retained_path:payload['baseline']=baseline
    np.savez_compressed(output/(cell+'-input.npz'), edges=edges,
                        voltage=(v_edges[:-1]+v_edges[1:])/2,
                        positions=positions, days=days, capacity=y,**payload)
    meta = dict(id=cell, protocol=protocol, split=role, original_role=data['split'],
                raw=str(raw), raw_sha256=data['source_sha256'], derived=str(source),
                derived_sha256=digest(source), retained_profile=str(retained_path) if retained_path else None,
                retained_profile_sha256=digest(retained_path) if retained_path else None,
                condition=data['condition'], counter_max_error_nominal_charges=discrepancy,
                bin_days=bin_days, voltage_bin_v=voltage_bin, tests=audits,
                histogram_voltage_bounds_v=[float(v_edges[0]),float(v_edges[-1])],
                history_prefix_included=include_prefix,absolute_charge_included=include_discharge,
                voltage_moments=voltage_moments,
                sparse_matrix_keys=list(histograms) if sparse else [],
                extra_input_boundaries=len(extra),
                initial_state_assumption='Fresh at first logged test; initial prior usage unknown' if include_prefix else 'Relative damage zero at first reference',
                overlap_audit=[r for r in data['tests'] if r.get('overlap_previous_s', 0)>0])
    save(output/(cell+'-input.json'), meta)
    return load_case(output, cell)


def load_case(output, cell):
    meta = json.loads((output/(cell+'-input.json')).read_text())
    with np.load(output/(cell+'-input.npz')) as arrays:
        meta.update({k: arrays[k] for k in arrays.files})
    for key in meta.get('sparse_matrix_keys',[]):
        meta[key]=csr_matrix((meta.pop(key+'_data'),meta.pop(key+'_indices'),meta.pop(key+'_indptr')),
                             shape=tuple(meta.pop(key+'_shape')))
    return meta


def trajectory(p, case, family, subdivisions=1):
    if family in ('constant','voltage'):
        weights=np.exp(p[1]*(case['voltage']-3.7)) if family=='voltage' else np.ones(len(case['voltage']))
        return np.exp(-np.exp(p[0])*np.r_[0., np.cumsum(case['dose']@weights)])[case['positions']]
    a, b, d0 = np.exp(p[:3])
    beta = p[3] if family in ('state_voltage','state_voltage_power') else 0.
    power = p[4] if family == 'state_voltage_power' else 2.
    exposure = case['dose'] @ np.exp(beta*(case['voltage']-3.7))
    h = 0.
    values = [1.]
    def rate(hazard):
        damage = -math.expm1(-hazard)
        return a/(damage+d0)+b*damage**power
    for dose in exposure:
        for _ in range(subdivisions):
            dx = dose/subdivisions
            k1 = rate(h)
            k2 = rate(h+dx*k1/2)
            k3 = rate(h+dx*k2/2)
            k4 = rate(h+dx*k3)
            h += dx*(k1+2*k2+2*k3+k4)/6
        values.append(math.exp(-h))
    return np.asarray(values)[case['positions']]


def fit(cases, family, seed, prefix):
    def residual(p):
        errors = []
        for case in cases:
            stop = int(.75*len(case['days'])) if prefix else len(case['days'])
            y = case['capacity']/case['capacity'][0]
            errors.extend((trajectory(p, case, family)[1:stop]-y[1:stop])/math.sqrt(stop-1))
        return errors
    bounds = ([-15.], [5.]) if family == 'constant' else ([-15.,0.],[5.,15.]) if family=='voltage' else (
        [-16., -16., math.log(.0001)]+([0.] if family in ('state_voltage','state_voltage_power') else [])+([.25] if family=='state_voltage_power' else []),
        [3., 8., math.log(.2)]+([15.] if family in ('state_voltage','state_voltage_power') else [])+([8.] if family=='state_voltage_power' else []))
    result = least_squares(residual, np.clip(seed, np.array(bounds[0])+1e-8,
                                           np.array(bounds[1])-1e-8), bounds=bounds, max_nfev=250)
    if not result.success:
        raise ValueError('Optimizer did not converge: '+result.message)
    return result.x


def run(output):
    plan=json.loads((output/'plan.json').read_text())
    save(output/'plan.json',dict(plan,source_sha256=digest(Path(__file__))))
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    cases=[]
    for protocol, cell, role in CELLS:
        cases.append(load_case(output,cell) if (output/(cell+'-input.npz')).exists()
                     else extract(protocol,cell,role,output))
        print('input',cell,flush=True)
    train=[c for c in cases if c['split']=='fit']
    # Derive the scale from the retained good/bad protocol forecasts, not a
    # generic chemistry reset. Alternative terms start from that same scale.
    slopes=[]
    for c in train:
        x=c['dose'].sum()
        slopes.append(-math.log(c['baseline'][-1]/c['capacity'][0])/x)
    scale=float(np.mean(slopes))
    seeds={'constant':[math.log(scale)],
           'voltage':[math.log(scale),1.],
           'state':[math.log(scale*.03),math.log(scale),math.log(.01)],
           'state_voltage':[math.log(scale*.03),math.log(scale),math.log(.01),1.]}
    if plan.get('retained_state_seed'):
        retained_path=Path(plan['retained_state_seed'])
        retained=json.loads(retained_path.read_text())
        seeds[retained['family']]=retained['parameters']
        if 'state_voltage_power' in plan['families']:
            seeds['state_voltage_power']=[*retained['parameters'][:4],2.]
    seeds={k:v for k,v in seeds.items() if k in plan['families']}
    selection=[]
    for family,seed in seeds.items():
        p=fit(train,family,seed,True)
        errors=[]
        for c in train:
            stop=int(.75*len(c['days']))
            errors.append(float(np.mean((trajectory(p,c,family)[stop:]-c['capacity'][stop:]/c['capacity'][0])**2)))
        score=math.sqrt(np.mean(errors))*100
        selection.append(dict(family=family,parameters=p.tolist(),forecast_rmse_pp=score))
        print('selection',family,score,p,flush=True)
    chosen=min(selection,key=lambda r:r['forecast_rmse_pp'])
    family=chosen['family'];p=fit(train,family,chosen['parameters'],False)
    frozen=dict(model_id='panasonic-ncr18650b',family=family,parameters=p.tolist(),
                qualification='two-protocol offline candidate',native_installed=False,
                selection=selection,plan=plan,seed_scale_from_retained=scale,
                state='D; h=-log(1-D) is a numerical coordinate, not another physical state',
                units='Exposure x=positive Ah/(3.25 Ah*1000); voltage V; a,b per x; beta per V',
                observation='C=C0*(1-D); cannot identify microscopic R1 from capacity alone')
    if family in ('state','state_voltage','state_voltage_power'):frozen['coefficients']=dict(a=float(np.exp(p[0])),b=float(np.exp(p[1])),d0=float(np.exp(p[2])),beta=float(p[3]) if family!='state' else 0.,power=float(p[4]) if family=='state_voltage_power' else 2.)
    # Freeze parameters before computing other-cell errors.
    save(output/'frozen-candidate.json',frozen)
    reports=[];curves=[]
    for c in cases:
        v=trajectory(p,c,family)*c['capacity'][0]
        e=(v-c['capacity'])/c['capacity'][0]
        refined=trajectory(p,c,family,4)*c['capacity'][0]
        r=dict(id=c['id'],protocol=c['protocol'],split=c['split'],
               rmse_pp=float(np.sqrt(np.mean(e*e))*100),
               max_abs_pp=float(np.max(np.abs(e))*100),
               baseline_rmse_pp=float(np.sqrt(np.mean(((c['baseline']-c['capacity'])/c['capacity'][0])**2))*100),
               step_refinement_max_ah=float(np.max(np.abs(v-refined))),
               final_measured_ah=float(c['capacity'][-1]),final_predicted_ah=float(v[-1]))
        reports.append(r)
        curves.append(dict(id=c['id']+'/'+c['protocol'],split=c['split'],days=c['days'].tolist(),
                           measured_capacity_ah=c['capacity'].tolist(),predicted_capacity_ah=v.tolist(),
                           baseline_capacity_ah=c['baseline'].tolist(),rmse_fraction=r['rmse_pp']/100))
        print('result',r,flush=True)
    save(output/'report.json',dict(selection=selection,chosen_family=family,cases=reports,
                                  frozen_sha256=digest(output/'frozen-candidate.json')))
    save(output/'status.json',dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,
        status='two-protocol approximation complete',stage='Accumulated damage and observed charging load',
        cases=curves,holdout='Two previously exposed other cells excluded from this fit; no final cells opened'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,c in zip(axes.flat,curves):
        ax.plot(c['days'],c['measured_capacity_ah'],'o',ms=3,label='Measured')
        ax.plot(c['days'],c['baseline_capacity_ah'],'--',label='Retained baseline')
        ax.plot(c['days'],c['predicted_capacity_ah'],label='State + load law')
        ax.set(title=c['id']+' / '+c['split'],xlabel='Physical days',ylabel='Capacity, Ah')
        ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
