"""All unsealed Kokam characterization ages: coupled electrical/shell checks.

Capacity comes from the retained cycle-aging law, initialized by the first
capacity reference only. Later measured capacities never set SOC. Fit voltage
on the four original training cells, freeze, then replay both voltage and shell
temperature for every usable characterization of the two development cells.
Snapshots have observed initial T; unlogged lifetime heat is not fabricated.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares

from .aging import cycle_hazard
from .characterization import hats, SOC
from .soc_polarization import state
from .oxford import calibration_cells
from .oxford_thermal import SOURCE,POLICY,MODEL,GEOMETRY
from .shell_response import prepare,simulate,curve
from .multi_rc import evaluate
from .sources import save,digest


def read_cells(names,electrical,aging,*,ocv_pair_only=False):
    fit,dev=calibration_cells(json.loads(POLICY.read_text()))
    if not set(names)<=set(fit+dev):raise ValueError('Sealed cells excluded')
    rows=[];rejected=[]
    for name in names:
        raw=loadmat(SOURCE,variable_names=[name],simplify_cells=True)[name]
        initial=raw['cyc0000']['OCVdc'];capacity0=abs(float(initial['q'][-1]-initial['q'][0]))/1000
        for label,record in sorted(raw.items()):
            n=int(label[3:]);retention=float(np.exp(-cycle_hazard(n,aging['epsilon'],aging['tau_drive_cycles'],aging['knee_drive_cycles'],aging['power'],aging['family'])))
            capacity=capacity0*retention
            families=(('OCVpair',('OCVdc','OCVch')),) if ocv_pair_only else (('C1',('C1dc','C1ch')),('OCVdc',('OCVdc',)))
            for family,keys in families:
                ident=name+'/'+label+'/'+family
                try:
                    parts=[]
                    for key in keys:
                        r=record[key];t=np.asarray(r['t'],dtype=float)*86400;q=np.asarray(r['q'],dtype=float)/1000;dt=np.diff(t)
                        if np.any(dt<=0):raise ValueError('Nonforward source clock')
                        i=np.r_[np.diff(q)[0]/dt[0]*3600,np.diff(q)/dt*3600]
                        parts.append(dict(time=t,current=i,voltage=np.asarray(r['v']),temperature_c=np.asarray(r['T'])))
                    if len(parts)>1 and not 0<=parts[1]['time'][0]-parts[0]['time'][-1]<1:
                        raise ValueError('Unlogged discharge/charge gap')
                    a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};a['time']-=a['time'][0]
                    if not all(np.isfinite(x).all() for x in a.values()):raise ValueError('Invalid source value')
                    a['ah']=np.r_[0.,np.cumsum(np.diff(a['time'])*a['current'][1:])/3600]
                    a['current_interpolation']='right_hold'
                    soc=1+a['ah']/capacity;basis=hats(soc)
                    select=np.r_[True,np.floor(a['time'][1:]/30)!=np.floor(a['time'][:-1]/30)]
                    rows.append(dict(id=ident,trace=a,capacity=capacity,retention=retention,age=n,family=family,
                        initial_capacity_ah=capacity0,basis=basis,selected=select,geometry=GEOMETRY,radial_layers=24,
                        target=a['voltage']-basis@electrical['ocv_v'],r0_basis=a['current']*(basis@electrical['r0_ohm'])))
                except (ValueError,KeyError) as error:rejected.append(dict(id=ident,reason=str(error)))
    return rows,rejected


def aged_model(base,p,row):
    d=1-row['retention'];branch=base['rc_branches'][0];r=branch['resistance_ohm']*np.exp(p[1]*d);cap=branch['capacitance_f']
    return dict(base,c20_discharge_capacity_ah=row['capacity'],ocv_v=(np.array(base['ocv_v'])+d*p[2:]).tolist(),
        r0_ohm=(np.array(base['r0_ohm'])*np.exp(p[0]*d)).tolist(),
        rc_branches=[dict(resistance_ohm=float(r),capacitance_f=cap,tau_s=float(r*cap))])


def run(electrical,thermal,aging_path,output):
    output.mkdir(parents=True,exist_ok=False)
    base=json.loads(electrical.read_text());base=base.get('parameters',base)
    therm=json.loads(thermal.read_text());aging=json.loads(aging_path.read_text());aging=aging.get('parameters',aging)
    if any(x['model_id']!=MODEL for x in (base,therm,aging)) or len(base['rc_branches'])!=1:raise ValueError('Compatible retained same-model seeds required')
    fit,dev=calibration_cells(json.loads(POLICY.read_text()))
    for name in ('oxford_aged_response.py','oxford_thermal.py','shell_response.py','cell_thermal.py','soc_polarization.py','multi_rc.py','polarization.py','aging.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(model_id=MODEL,source=str(SOURCE),source_sha256=digest(SOURCE),
        seeds={str(p):digest(p) for p in (electrical,thermal,aging_path)},split=str(POLICY),split_sha256=digest(POLICY),
        training=fit,development=dev,final_cells_decoded=False,
        capacity='Initial OCVdc capacity only times retained cycle-aging prediction; no later measured capacity feeds SOC',
        thermal='Frozen fresh pouch cp/k/h/entropy, current-derived dissipative heat from age-dependent electrical model',
        exposure='Documented Artemis cycle count; independently initialized characterization snapshots, not full lifetime replay',
        selection='Every third characterization age withheld inside training cells; development cells never fit',
        limits=['Nominal chamber not logged ambient; initial T bath proxy per snapshot','No claim of observed core T or identifiable laminate properties']))
    rows,rejected=read_cells(fit,base,aging);branch=base['rc_branches'][0];c=branch['capacitance_f'];rref=branch['resistance_ohm']
    for row in rows:row['unit_basis']=np.ones((len(row['trace']['time']),1))
    def prediction(p,row):
        d=1-row['retention'];a=row['trace'];v,j=state(a['time'],a['current'],row['unit_basis'],[np.log(rref)+p[1]*d,np.log(c)])
        ohmic=row['r0_basis']*np.exp(p[0]*d)
        residual=ohmic+v+d*(row['basis']@p[2:])-row['target']
        jac=np.column_stack([d*ohmic,d*j[:,0],d*row['basis']])
        return residual,jac
    def optimize(full,start):
        cache={}
        def calculate(p):
            if 'p' in cache and np.array_equal(cache['p'],p):return cache['result']
            values=[.1*np.diff(p[2:]),.01*p[2:]]
            penalty=np.zeros((len(SOC)-1,len(p)));penalty[:,2:]=.1*np.diff(np.eye(len(SOC)),axis=0)
            jacobians=[penalty,np.c_[np.zeros((len(SOC),2)),.01*np.eye(len(SOC))]]
            for row in rows:
                if not full and (row['age']//100)%3==2:continue
                error,jac=prediction(p,row);mask=row['selected'];w=1/np.sqrt(mask.sum()*len(rows))
                values.append(error[mask]*w);jacobians.append(jac[mask]*w)
            # Preserve monotonically increasing equilibrium curves throughout
            # the observed degradation range; reject any residual violation.
            extreme=np.array(base['ocv_v'])+max(1-r['retention'] for r in rows)*p[2:]
            violation=np.minimum(np.diff(extreme),0.)
            values.append(100*violation)
            pj=np.zeros((len(SOC)-1,len(p)));pj[:,2:]=100*max(1-r['retention'] for r in rows)*np.diff(np.eye(len(SOC)),axis=0)*(violation<0)[:,None]
            jacobians.append(pj)
            result=np.concatenate(values),np.vstack(jacobians);cache.update(p=p.copy(),result=result);return result
        result=least_squares(lambda p:calculate(p)[0],start,jac=lambda p:calculate(p)[1],
            bounds=(np.r_[0.,0.,np.full(len(SOC),-1.)],np.r_[20.,20.,np.ones(len(SOC))]),max_nfev=100,x_scale='jac')
        if not result.success:raise ValueError('Aged electrical fit did not converge')
        return result.x
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',stage='All characterization ages; electrical age-law fit',cases=[],
        thermal_description='Kokam pouch: frozen finite laminate/core heat transfer. Age-dependent electrical losses; no reset between discharge and charge.',
        thermal_plot_title='Aged Kokam: measured and predicted surface',sensor_label='Predicted laminate',bath_label='Initial-equilibrium bath proxy',
        holdout='Cell4/8 excluded; Cell6/7 development only')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');tmp=link.with_name('status.kokam-aged.tmp');tmp.unlink(missing_ok=True);tmp.symlink_to((output/'status.json').resolve());tmp.replace(link)
    p=optimize(False,np.zeros(2+len(SOC)));scores=[float(np.mean(prediction(p,r)[0][r['selected']]**2)) for r in rows if (r['age']//100)%3==2]
    p=optimize(True,p)
    for r in rows:
        if min(np.diff(aged_model(base,p,r)['ocv_v'])) < -1e-5:raise ValueError('Nonmonotonic aged equilibrium curve')
    candidate=dict(model_id=MODEL,qualification='candidate',native_installed=False,parameters=p.tolist(),
        equation='R0=R0fresh*exp(a0*(1-retention)); R1=R1fresh*exp(a1*(1-retention)); C1 fixed; U=Ufresh+(1-retention)*deltaU(SOC)',
        retained_capacity_law=str(aging_path),retained_thermal=str(thermal),retained_electrical=str(electrical),
        training_block_voltage_rmse_v=float(np.sqrt(np.mean(scores))),source_plan=str(output/'plan.json'))
    save(output/'frozen-candidate.json',candidate)
    # Free fitting matrices; retain source traces only for complete replay.
    for r in rows:
        for key in ('basis','unit_basis','target','r0_basis'):r.pop(key,None)
    checks,more=read_cells(dev,base,aging);rejected+=more
    save(output/'input-rejections.json',rejected)
    reports=[]
    for role,collection in (('fit',rows),('development_check',checks)):
        for row in collection:
            m=aged_model(base,p,row);prepare([row],m);out,net=simulate(np.array(therm['parameters']),row)
            error=out['shell_k']-273.15-row['trace']['temperature_c'];vm,_=evaluate(m,row['trace'])
            item=dict(id=row['id'],split=role,age_cycles=row['age'],family=row['family'],predicted_retention=row['retention'],
                shell_rmse_k=float(np.sqrt(np.mean(error**2))),shell_max_abs_k=float(max(abs(error))),
                core_max_c=float(max(out['core_k'])-273.15),thermal_max_residual_j=float(max(abs(out['residual_j']))),
                thermal_total_residual_j=float(sum(out['residual_j'])),voltage_rmse_v=vm['voltage_rmse_v'],voltage_max_abs_v=vm['voltage_max_abs_v'],
                soc_min=vm['soc_min'],soc_max=vm['soc_max'],rc_max_residual_j=row['heat']['rc_residual_j'])
            reports.append(item)
            # Keep a bounded GUI selection spanning ages, all metrics in report.
            if row['family']=='C1' and (row['age']%1000==0 or role=='development_check' and row['age']%500==0):
                status['cases'].append(curve(row,out))
            status.update(stage='Replay '+row['id'],completed=len(reports),expected=len(rows)+len(checks))
            if len(reports)%10==0:save(output/'report.json',reports);save(output/'status.json',status);print(len(reports),'/',len(rows)+len(checks),row['id'],item['shell_rmse_k'],flush=True)
            for key in ('_operator','_network','heat'):row.pop(key,None)
    save(output/'report.json',reports)
    status.update(status='all unsealed characterization snapshots evaluated',stage='Frozen aging-dependent electrical and pouch thermal replay complete')
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('electrical','thermal','aging','output'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.electrical,a.thermal,a.aging,a.output)
