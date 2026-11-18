"""Compare interval mean to the real CUDA pair process (not MC variance)."""
import argparse
import json
from pathlib import Path

import numpy as np
from gas_sparse_interval import GasGraph,sparse_radau_interval


def compare(fixtures, directory):
    rows=[];seen=set()
    for line in fixtures.read_text().splitlines():
        f=json.loads(line)
        if f.get('dt_s')!=.2 or 'initial' not in f:continue
        if f['case'] in seen:continue
        seen.add(f['case'])
        path=directory/('mc-'+f['case']+'.jsonl')
        if not path.exists():continue
        edges=[(0,1),(2,3)] if f['case']=='blocked' else [(0,1),(1,2),(2,3)]
        g=GasGraph(np.array(f['volumes']),np.array(f['solid_capacity']),np.array(edges),
                   np.full(len(edges),.7*.1*np.sqrt(287*300)))
        result,diag=sparse_radau_interval(g,np.array(f['initial']),.2)
        t,p=g.observables(result)
        for ln in path.read_text().splitlines():
            r=json.loads(ln)
            tref=np.array(f['reference_k']);pref=np.array(f['reference_pressure'])
            # Temperature SEM was emitted per node; the older CUDA probe only
            # emitted a worst-node bound for pressure. Triangle inequality
            # gives a conservative bound for candidate-vs-MC pressure.
            tb=max((abs(t-r['temperature_k'])+4*np.array(r['temperature_sem_k']))/tref)
            pb=r['pressure_bound_4sem']+max(abs(p-pref)/pref)
            rows.append(dict(case=f['case'],step_s=r['step_s'],fraction=r['fraction'],
                replicas=r['replicas'],temperature_difference_bound_4sem=float(tb),
                pressure_difference_conservative_bound_4sem=float(pb),
                pressure_mean_difference=float(max(abs(p-r['pressure_relative_atm'])/pref)),
                saturated_visits=r['saturated_visits'],mc_balance=r['max_balance_error'],
                candidate_balance=diag['balance'],passes_one_percent=bool(tb<=.01 and pb<=.01),
                stochastic_variance_qualified=False))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixtures',type=Path);p.add_argument('directory',type=Path)
    args=p.parse_args()
    for row in compare(args.fixtures,args.directory):print(json.dumps(row))
