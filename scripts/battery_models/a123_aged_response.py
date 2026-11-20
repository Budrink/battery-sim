"""All unsealed A123 age characterizations, with finite cylinder/shell replay.

These are independently initialized characterization snapshots. The source
WLTP lifetime has missing inputs, so this is not a closed lifetime simulation.
Capacity is predicted by the retained nominal-exposure law, never reset to a
later measured capacity. Whole 206k cell remains sealed.
"""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile
import numpy as np
from scipy.optimize import least_squares

from .a123_electrical import ROOT, MODEL
from .a123_thermal import GEOMETRY
from .a123_capacity_refine import response
from .characterization import load, hats
from .soc_polarization import state
from .shell_response import prepare, simulate, curve
from .multi_rc import evaluate
from .sources import save, digest


def read_rows(output, aging):
    policy=json.loads(Path('data/model-registry/splits/a123-26650-aging-v1-v3.json').read_text())
    manifest=json.loads((ROOT/'source-manifest.json').read_text())
    identity=json.loads(Path(aging['identity_evidence']).read_text())['nominal_protocol_inputs']
    rows=[];rejected=[];seen={}
    for cell in policy['fit']:
        entry=next(e for e in manifest['files'] if e['path'].endswith(cell+'.zip'))
        archive=ROOT/entry['path']
        if entry['status']!='verified' or digest(archive)!=entry['sha256']:raise ValueError('Unverified source')
        with ZipFile(archive) as z:
            names=[n for n in z.namelist() if re.search(r'_(HPPC|Cap_1Ca|Cap_1Cb)\.mat$',n)]
            for name in sorted(names):
                try:
                    age=int(re.search(r'/Cycle (\d+)/',name)[1])
                    family=re.search(r'_(HPPC|Cap_1Ca|Cap_1Cb)\.mat$',name)[1]
                    path=output/'inputs'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name))
                    a=load(path);a['time']-=a['time'][0]
                    if a['source_sha256'] in seen:
                        raise ValueError('Exact source duplicate of '+seen[a['source_sha256']])
                    seen[a['source_sha256']]=name
                    if abs(a['current'][0])>.02:raise ValueError('Unknown initial RC/thermal state: starts under load')
                    q=np.r_[0.,np.cumsum(np.diff(a['time'])*a['current'][1:])/3600]
                    discrepancy=float(max(abs(q-(a['ah']-a['ah'][0]))))
                    if discrepancy>.01:raise ValueError('Current/counter discrepancy '+str(discrepancy)+' Ah')
                    a.update(ah=q,current_interpolation='right_hold')
                    retention=float(response(np.array(aging['parameters']),age*identity['positive_charge_per_wltp_ah'][cell],identity['current_rms_a'][cell]))
                    capacity=2.5*retention
                    mask=np.r_[True,np.floor(a['time'][1:]/20)!=np.floor(a['time'][:-1]/20)]
                    rows.append(dict(id=name,trace=a,cell=cell,age=age,family=family,retention=retention,
                        capacity=capacity,selected=mask,counter_error_ah=discrepancy,geometry=GEOMETRY,radial_layers=48))
                except (ValueError,KeyError) as error:rejected.append(dict(id=name,reason=str(error)))
    return rows,rejected


def aged_model(base,p,row):
    d=1-row['retention'];branches=[]
    for branch in base['rc_branches']:
        resistance=branch['resistance_ohm']*np.exp(p[1]*d)
        branches.append(dict(resistance_ohm=float(resistance),capacitance_f=branch['capacitance_f'],tau_s=float(resistance*branch['capacitance_f'])))
    return dict(base,c20_discharge_capacity_ah=row['capacity'],
        r0_ohm=(np.array(base['r0_ohm'])*np.exp(p[0]*d)).tolist(),
        rc_branches=branches)


def run(electrical,thermal,aging_path,output):
    output.mkdir(parents=True,exist_ok=False)
    def parameters(path):
        value=json.loads(path.read_text());return value['parameters'] if isinstance(value.get('parameters'),dict) else value
    base=parameters(electrical);therm=parameters(thermal);aging=parameters(aging_path)
    if any(m['model_id']!=MODEL for m in (base,therm,aging)) or not base['rc_branches']:raise ValueError('Incompatible seeds')
    for name in ('a123_aged_response.py','a123_capacity_refine.py','a123_thermal.py','shell_response.py','cell_thermal.py','soc_polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(model_id=MODEL,seeds={str(p):digest(p) for p in (electrical,thermal,aging_path)},
        geometry=GEOMETRY,training='HPPC and 1Ca from original 95k/300k training cells; every third age withheld internally',
        development='1Cb snapshots withheld from electrical age-law fit',final_cells_opened=False,
        capacity='Retained nominal-exposure prediction times rated2.5Ah; no measured aged capacity in predictor',
        thermal='Frozen fresh cylinder/shell response; initial surface temperature = constant bath proxy',
        limits=['Independent snapshots, not closed lifetime: missing WLTP inputs persist',
            'Both cells already training for aging; internal protocol checks are not independent whole-cell validation',
            'OCV and entropy frozen; R0 and R1 age scaling fit, fixed capacitor']))
    rows,rejected=read_rows(output,aging);save(output/'input-rejections.json',rejected)
    training=[r for r in rows if r['family']!='Cap_1Cb']
    for r in training:
        a=r['trace'];basis=hats(1+a['ah']/r['capacity']);r['target']=a['voltage']-basis@base['ocv_v']
        r['ohmic']=a['current']*(basis@base['r0_ohm']);r['unit']=np.ones((len(a['time']),1))
    def prediction(p,r):
        a=r['trace'];d=1-r['retention']
        v=np.zeros(len(a['time']));gradient=np.zeros(len(v))
        for branch in base['rc_branches']:
            vb,j=state(a['time'],a['current'],r['unit'],[np.log(branch['resistance_ohm'])+p[1]*d,np.log(branch['capacitance_f'])])
            v+=vb;gradient+=d*j[:,0]
        ohmic=r['ohmic']*np.exp(p[0]*d)
        return v+ohmic-r['target'],np.c_[d*ohmic,gradient]
    def fit(full,start):
        cache={}
        def value(p):
            if 'p' in cache and np.array_equal(cache['p'],p):return cache['result']
            residual=[];jac=[]
            for r in training:
                if not full and (r['age']//300)%3==2:continue
                e,j=prediction(p,r);mask=r['selected'];w=1/np.sqrt(mask.sum()*len(training))
                residual.append(e[mask]*w);jac.append(j[mask]*w)
            result=np.concatenate(residual),np.vstack(jac);cache.update(p=p.copy(),result=result);return result
        result=least_squares(lambda p:value(p)[0],start,jac=lambda p:value(p)[1],bounds=([0.,0.],[20.,20.]),max_nfev=80)
        if not result.success:raise ValueError('Age impedance fit did not converge')
        return result.x
    p=fit(False,np.array([1.,1.]));internal=[np.mean(prediction(p,r)[0][r['selected']]**2) for r in training if (r['age']//300)%3==2]
    p=fit(True,p)
    save(output/'frozen-candidate.json',dict(model_id=MODEL,qualification='candidate',native_installed=False,parameters=p.tolist(),
        equation='R0=R0fresh*exp(p0*(1-retention)); R1=R1fresh*exp(p1*(1-retention)); C1 fixed',
        retained_electrical=str(electrical),retained_thermal=str(thermal),retained_capacity=str(aging_path),
        internal_voltage_rmse_v=float(np.sqrt(np.mean(internal))),source_plan=str(output/'plan.json')))
    for r in training:
        for k in ('target','ohmic','unit'):r.pop(k,None)
    reports=[];status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],
        thermal_description='A123: retained finite steel shell and core. Age-dependent Joule and RC heat.',
        thermal_plot_title='A123 aged shell response',sensor_label='Calculated shell',bath_label='Initial-equilibrium bath proxy',holdout='206k whole cell sealed')
    for r in rows:
        m=aged_model(base,p,r);prepare([r],m);out,_=simulate(np.array(therm['parameters']),r)
        e=out['shell_k']-273.15-r['trace']['temperature_c'];vm,_=evaluate(m,r['trace'])
        item=dict(id=r['id'],age=r['age'],family=r['family'],split='development_check' if r['family']=='Cap_1Cb' else 'fit',
            shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),voltage_rmse_v=vm['voltage_rmse_v'],
            voltage_max_abs_v=vm['voltage_max_abs_v'],soc_min=vm['soc_min'],soc_max=vm['soc_max'],counter_error_ah=r['counter_error_ah'],
            predicted_retention=r['retention'],thermal_max_residual_j=float(max(abs(out['residual_j']))),
            thermal_total_residual_j=float(sum(out['residual_j'])),rc_max_residual_j=r['heat']['rc_residual_j'])
        reports.append(item)
        if r['age']%1500==0 and r['family']=='Cap_1Cb':status['cases'].append(curve(r,out))
        if len(reports)%10==0:
            status.update(stage='Age snapshot '+r['id'],completed=len(reports),expected=len(rows))
            save(output/'report.json',reports);save(output/'status.json',status)
            print(len(reports),'/',len(rows),item['shell_rmse_k'],flush=True)
        for k in ('_operator','_network','heat'):r.pop(k,None)
    status.update(status='all admissible age snapshots evaluated',completed=len(reports),expected=len(rows))
    save(output/'report.json',reports);save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('electrical','thermal','aging','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.electrical,a.thermal,a.aging,a.output)
