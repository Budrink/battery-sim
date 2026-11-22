"""Exact reference endpoints and refined inputs for paired RTP25 discharges.

Capacity remains an endpoint accessibility proxy in this research screen.
Refining forcing endpoints does not turn it into a voltage-cutoff model.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .sources import save,digest
from .state_aging_pair import BASE,CELLS,extract,load_case


def schedule(source):
    references=source['references'];origin=references[0]['absolute_day']
    tests={t['test']:t for t in source['tests']}
    rows=[]
    for index,ref in enumerate(references):
        test=tests[ref['test']]
        pair=test['capacity_repeats']
        if test['label']!='RTP25' or len(pair)!=2:
            raise ValueError('Expected two complete RTP25 discharges')
        days=[test['start_day']+p['end_s']/86400-origin for p in pair]
        starts=[test['start_day']+p['start_s']/86400-origin for p in pair]
        if not (starts[0]<days[0]<starts[1]<days[1]):
            raise ValueError('Nonsequential reference discharges')
        if abs(pair[1]['capacity_ah']-ref['capacity_ah'])>1e-9 or abs(days[1]-(ref['absolute_day']-origin))>1e-9:
            raise ValueError('Second repeat is not the retained reference')
        rows.append(dict(reference=index,test=test['test'],first_day=days[0],second_day=days[1],
            first_start_day=starts[0],second_start_day=starts[1],first_ah=pair[0]['capacity_ah'],second_ah=pair[1]['capacity_ah'],
            first_temperature_c=pair[0]['temperature_median_c'],second_temperature_c=pair[1]['temperature_median_c']))
    return rows


def load(folder,cell):
    case=load_case(folder,cell)
    rows=json.loads((folder/(cell+'-repeats.json')).read_text())['pairs']
    days=np.array([r['first_day'] for r in rows])
    positions=np.searchsorted(case['edges'],days)
    if not np.array_equal(case['edges'][positions],days):
        raise ValueError('First discharge endpoint absent from input integration grid')
    case.update(first_positions=positions,first_capacity=np.array([r['first_ah'] for r in rows]),repeat_rows=rows)
    return case


def first_prediction(case,result):
    return result['available'][case['first_positions']]/result['available'][case['positions'][0]]


def contrast_errors(case,result):
    predicted=result['prediction']-first_prediction(case,result)
    observed=(case['capacity']-case['first_capacity'])/case['capacity'][0]
    return predicted-observed


def contrast_residual(case,result,stop,weight=1.):
    # One pair per retained second-discharge reference. The held-out pair is
    # entirely excluded, including its first discharge, when prefix fitting.
    return math.sqrt(weight/stop)*contrast_errors(case,result)[:stop]


def prepare(output,bin_days=.03125,voltage_bin=.00625,pair_step_s=300.,sparse=False):
    output.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for protocol,cell,role in CELLS:
        path=BASE/protocol/'sources'/(cell+'.json')
        rows=schedule(json.loads(path.read_text()))
        extra=[]
        for row in rows:
            extra.extend([row[k] for k in ('first_start_day','first_day','second_start_day','second_day')])
            extra.extend(np.arange(row['first_start_day'],row['second_day'],pair_step_s/86400))
        case=extract(protocol,cell,role,output,bin_days=bin_days,voltage_bin=voltage_bin,
            include_prefix=True,include_discharge=True,voltage_moments=True,extra_days=np.unique(extra),sparse=sparse)
        save(output/(cell+'-repeats.json'),dict(source=str(path),source_sha256=digest(path),pairs=rows,
            measurement='First and second complete RTP25 ~1C discharge to2.5V; original source times',
            pair_grid_max_s=pair_step_s,observation_limit='Endpoint accessible-stock proxy, not closed electrical discharge simulation'))
        manifest.append(dict(cell=cell,shape=list(case['dose'].shape),input_sha256=digest(output/(cell+'-input.npz')),
            metadata_sha256=digest(output/(cell+'-input.json')),repeat_sha256=digest(output/(cell+'-repeats.json'))))
        print(cell,'pairs',len(rows),'bins',len(case['edges'])-1,flush=True)
        del case
    save(output/'manifest.json',dict(cases=manifest,bin_days=bin_days,voltage_bin_v=voltage_bin,pair_step_s=pair_step_s,
        sparse=sparse,source_sha256=digest(Path(__file__)),extractor_sha256=digest(Path(__file__).with_name('state_aging_pair.py')),
        fit=['2_117','2_079'],development=['2_118','2_081'],final_opened=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--bin-days',type=float,default=.03125)
    parser.add_argument('--voltage-bin',type=float,default=.00625)
    parser.add_argument('--pair-step-s',type=float,default=300.)
    parser.add_argument('--sparse',action='store_true')
    args=parser.parse_args();prepare(args.output,args.bin_days,args.voltage_bin,args.pair_step_s,args.sparse)
