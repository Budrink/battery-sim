"""Compare sparse Patankar interval moments to archived refined gas oracles."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from gas_sparse_interval import GasGraph,patankar_interval,sparse_radau_interval


def run(inputs,output,corrections,stages,method):
    output.mkdir(parents=True,exist_ok=False)
    with (output/'results.jsonl').open('w') as log:
        for source in inputs:
            seen=set()
            for line in source.read_text().splitlines():
                r=json.loads(line)
                key=(r.get('case'),r.get('dt_s'))
                if 'initial' not in r or key in seen:continue
                seen.add(key)
                edges=r.get('edges',[(0,1),(2,3)] if r['case']=='blocked' else [(0,1),(1,2),(2,3)])
                k=.7*.1*np.sqrt(287.*300.)*r.get('conductance_scale',1.)
                graph=GasGraph(np.array(r['volumes']),np.array(r['solid_capacity']),
                               np.array(edges,dtype=int),np.full(len(edges),k))
                for count in corrections:
                    before=time.monotonic()
                    row=dict(case=r['case'],source=str(source),dt_s=r['dt_s'],method=method,
                             conductance_scale=r.get('conductance_scale',1.),corrections=count,stages=stages)
                    try:
                        state,diagnostics=(sparse_radau_interval(graph,np.array(r['initial']),r['dt_s'],stages)
                            if method=='sparse-radau' else patankar_interval(graph,np.array(r['initial']),r['dt_s'],stages,count))
                        t,p=graph.observables(state);tr=np.array(r['reference_k']);pr=np.array(r['reference_pressure'])
                        row.update(temperature_relative_error=float(max(abs(t-tr)/tr)),
                                   pressure_relative_error=float(max(abs(p-pr)/pr)),**diagnostics)
                    except (ValueError,RuntimeError,FloatingPointError) as e:row['failed']=str(e)
                    row['wall_s']=time.monotonic()-before
                    text=json.dumps(row,allow_nan=False);log.write(text+'\n');log.flush();print(text,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--corrections',nargs='+',type=int,default=[4,8,16,32])
    p.add_argument('--stages',type=int,default=7)
    p.add_argument('--method',choices=['patankar','sparse-radau'],default='patankar')
    a=p.parse_args();run(a.inputs,a.output,[0] if a.method=='sparse-radau' else a.corrections,a.stages,a.method)
