"""Training-only slow/accelerating capacity family selection for fixed protocols.

No final cells are opened and no thermal/chemical law is inferred. Two-rate
capacity loss is total protocol loss, not an additional independent calendar
term. Previously validated profiles are preserved; these remain candidates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .sources import digest,save


def predict(p,x,family):
    if family=='power':return np.exp(-np.exp(p[0])*x**p[1])
    return np.exp(-np.exp(p[0])*np.sqrt(x)-np.exp(p[1])*x**p[2])


def fit(cases,prior,family,full):
    def residual(p):
        values=[]
        for c in cases:
            q=np.array([r['positive_nominal_charges']/1000 for r in c['references']]);y=np.array([r['capacity_ah'] for r in c['references']]);index=np.arange(len(y))
            mask=(index>0)&(True if full else index%3!=2)
            values.append((predict(p,q,family)[mask]-y[mask]/y[0])/np.sqrt(mask.sum()))
        return np.concatenate(values)
    # Reuse the retained same-family coefficients. For the alternative family,
    # project the existing loss and its log-slope at x=1 into an initial seed.
    if 'family' in prior:
        old=np.asarray(prior['parameters'])
        if prior['family']=='power':a=np.exp(old[0]);power=old[1]
        else:
            aa,bb=np.exp(old[:2]);a=aa+bb;power=(.5*aa+old[2]*bb)/a
    else:a,power=prior['a'],prior['power']
    if family=='power':initial=[np.log(a),power];bounds=([-20.,.1],[3.,6.])
    else:
        qmax=max(c['references'][-1]['positive_nominal_charges']/1000 for c in cases)
        initial=[np.log(.5*a*qmax**(power-.5)),np.log(.5*a),max(1.,power)]
        bounds=([-20.,-20.,1.],[3.,3.,6.])
    if prior.get('family')==family:initial=prior['parameters']
    initial=np.clip(initial,np.array(bounds[0])+1e-10,np.array(bounds[1])-1e-10)
    result=least_squares(residual,initial,bounds=bounds,jac='cs',max_nfev=1000)
    if not result.success:raise ValueError('Capacity family did not converge')
    return result.x


def run(output,extra_priors=()):
    output.mkdir(parents=True,exist_ok=False);(output/'source.py').write_bytes(Path(__file__).read_bytes())
    # Manifest role is inspected before any observation decode. No final files.
    sources={}
    for manifest in sorted(Path('data/calibration').glob('model-ncr*/**/manifest.json')):
        value=json.loads(manifest.read_text())
        for row in value.get('cases',[]):
            if row.get('split') not in ('fit','development_check') or 'derived_sha256' not in row:continue
            path=manifest.parent/(row['id']+'.json')
            if path.exists() and digest(path)==row['derived_sha256']:
                sources[(row['protocol'],row['id'])]=dict(path=str(path),sha256=row['derived_sha256'],split=row['split'])
    priors={}
    for path in sorted(Path('examples/battery-models').glob('panasonic-ncr18650b-l*-aging-v1.json')):
        newer=path.with_name(path.name.replace('-v1.json','-v2.json'))
        path=newer if newer.exists() else path
        value=json.loads(path.read_text());value=value.get('parameters',value);priors[value['protocol']]=path
    for path in extra_priors:
        value=json.loads(path.read_text());value=value.get('parameters',value)
        priors.setdefault(value['protocol'],path)
        # A scoped, documented promotion of an already exposed development
        # cell must not be undone by lexicographic ordering of old manifests.
        series=Path(value['source_series']);manifest=json.loads((series/'manifest.json').read_text())
        for row in manifest['cases']:
            if row.get('original_source_split')!='development_check' or row['split']!='fit':continue
            source=series/(row['id']+'.json')
            if digest(source)!=row['derived_sha256']:raise ValueError('Changed promoted input')
            data=json.loads(source.read_text())
            if not data.get('role_change'):raise ValueError('Undocumented role change')
            sources[(row['protocol'],row['id'])]=dict(path=str(source),sha256=row['derived_sha256'],split='fit',promotion=data['role_change'],seed=str(path))
    priors=[priors[code] for code in sorted(priors)]
    save(output/'plan.json',dict(priors={str(p):digest(p) for p in priors},sources=list(sources.values()),
        selection='Every third training reference withheld; frozen coefficients before other-cell checks',
        final_cells_opened=False,qualification='Capacity-only conditional candidates, not native thermal laws'))
    all_reports={}
    for path in priors:
        prior=json.loads(path.read_text());prior=prior.get('parameters',prior);protocol=prior['protocol'];folder=output/protocol;folder.mkdir()
        selected=[s for (code,_),s in sources.items() if code==protocol]
        train=[json.loads(Path(s['path']).read_text()) for s in selected if s['split']=='fit']
        if not train:
            all_reports[protocol]=dict(error='No verified unsealed training source');continue
        history=[];best=None
        for family in ('power','sqrt_plus_power'):
            p=fit(train,prior,family,False);errors=[]
            for c in train:
                y=np.array([r['capacity_ah'] for r in c['references']]);q=np.array([r['positive_nominal_charges']/1000 for r in c['references']]);mask=np.arange(len(y))%3==2
                errors.append(np.mean((predict(p,q,family)[mask]-y[mask]/y[0])**2))
            score=float(np.sqrt(np.mean(errors)));history.append(dict(family=family,withheld_training_rmse_fraction=score))
            if best is None or score<best[0]:best=(score,family)
        score,family=best;p=fit(train,prior,family,True)
        frozen=dict(prior,family=family,parameters=p.tolist(),selection=history,
            equation='C/C0=exp(-exp(p0)*x^p1)' if family=='power' else 'C/C0=exp(-exp(p0)*sqrt(x)-exp(p1)*x^p2); x=positive nominal charges/1000',
            retained_prior=str(path),retained_prior_sha256=digest(path),qualification='candidate',native_installed=False,
            training_cells=[c['id'] for c in train],final_validation_opened=False)
        series=folder/'sources';series.mkdir();manifest_cases=[]
        for s in selected:
            src=Path(s['path']);c=json.loads(src.read_text());(series/(c['id']+'.json')).write_bytes(src.read_bytes())
            manifest_cases.append(dict(id=c['id'],protocol=protocol,split=c['split'],derived_sha256=s['sha256']))
        save(series/'manifest.json',dict(model_id=prior['model_id'],cases=manifest_cases,original_sources=selected))
        frozen.update(source_series=str(series),source_manifest_sha256=digest(series/'manifest.json'),development_cells=[c['id'] for c in manifest_cases if c['split']=='development_check'])
        for key in ('a','power'):frozen.pop(key,None)
        save(folder/'frozen-candidate.json',frozen)
        checks=[json.loads(Path(s['path']).read_text()) for s in selected if s['split']=='development_check'];reports=[];curves=[]
        for c in train+checks:
            if c['condition']!=prior['condition']:raise ValueError('Different protocol boundary')
            y=np.array([r['capacity_ah'] for r in c['references']]);q=np.array([r['positive_nominal_charges']/1000 for r in c['references']]);v=predict(p,q,family)*y[0];e=(v-y)/y[0]
            old=y[0]*(predict(prior['parameters'],q,prior['family']) if 'family' in prior else np.exp(-prior['a']*q**prior['power']))
            item=dict(id=c['id'],split=c['split'],rmse_fraction=float(np.sqrt(np.mean(e*e))),max_abs_fraction=float(max(abs(e))),
                previous_rmse_fraction=float(np.sqrt(np.mean(((old-y)/y[0])**2))),references=len(y))
            reports.append(item);curves.append(dict(id=c['id']+'/'+protocol,split=c['split'],days=[r['days'] for r in c['references']],measured_capacity_ah=y.tolist(),predicted_capacity_ah=v.tolist(),rmse_fraction=item['rmse_fraction']))
        save(folder/'report.json',reports);save(folder/'status.json',dict(kind='calendar_capacity',model=prior['model_id'],run=output.name,status='candidate evaluated',stage=protocol+' '+family,cases=curves,holdout='Final cells excluded'))
        all_reports[protocol]=dict(family=family,selection=history,cases=reports,profile=str(folder/'frozen-candidate.json'))
        save(output/'report.json',all_reports);print(protocol,family,[(r['split'],round(r['rmse_fraction']*100,3)) for r in reports],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--extra-prior',type=Path,action='append',default=[])
    a=p.parse_args();run(a.output,a.extra_prior)
