"""Fresh recomputation of a frozen HG2 observational mixture."""
import argparse
import json
from pathlib import Path
import numpy as np
from .protocol_stock_data import load
from .protocol_stock import trajectory,qualify
from .thermal_maturation import Simulator
from .hg2_capacity_mixture import retention
from .protocol_stock_campaign import scores
from .sources import digest,save


def run(profile_path,output):
    output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(profile_path.read_text());cases,_,evidence,_,_=load('lg-inr18650hg2')
    for k in ('prior','stock'):
        path=Path(profile[k+'_profile'])
        if digest(path)!=profile[k+'_sha256']:raise ValueError('Frozen '+k+' profile changed')
    stock=json.loads(Path(profile['stock_profile']).read_text());sim=Simulator(output/'kernel',age_structured=False)
    rows={};numerics={};curves=[]
    for c in cases:
        p=stock['regime_coefficients'][c['group']];q,_=trajectory(sim,p['parameters'],c,p['reversible'])
        value=c['capacity'][0]*retention(c['baseline']/c['capacity'][0],q,c['family'],profile['weights'],
                                         known_regime=c['group'] in profile['known_regimes'])
        rows[c['id']]=scores(c,value);numerics[c['id']]=qualify(sim,p,c)
        curves.append(dict(id=c['id'],split=c['split'],days=c['clock'].tolist(),
            measured_capacity_ah=c['capacity'].tolist(),predicted_capacity_ah=value.tolist(),
            rmse_fraction=rows[c['id']]['rmse_fraction']))
    aggregate={}
    for split in sorted({c['split'] for c in cases}):
        v=[r for r in rows.values() if r['split']==split]
        aggregate[split]=dict(cells=len(v),rmse_ah=float(np.sqrt(np.mean([r['rmse_ah']**2 for r in v]))),
                              cells_over_01ah=sum(r['rmse_ah']>.1 for r in v),max_abs_ah=max(r['max_abs_ah'] for r in v))
    save(output/'report.json',dict(profile=str(profile_path),profile_sha256=digest(profile_path),evidence=evidence,
        aggregate=aggregate,cases=rows,numerical_checks_passed=all(v['passed'] for v in numerics.values())))
    save(output/'numerics.json',numerics)
    save(output/'status.json',dict(kind='calendar_capacity',model='lg-inr18650hg2',run=output.name,
        status='frozen research profile replay complete',stage='Fresh states, numerical checks and other-cell assessment',
        holdout='Previously viewed cells; not pristine independent validation',cases=curves,assessment=json.dumps(aggregate)))
    print(json.dumps(aggregate),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.profile,a.output)
