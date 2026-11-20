"""Charge imbalance between equivalent HG2 room-temperature empty checkups.

An electrical observation, not automatically lithium inventory or reaction
heat: counter rounding, unlogged current and changing cutoff capacity remain
possible contributors. No capacity/SOC/voltage outcomes are fitted here.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .sources import digest,save


def audit(series_path,output):
    output.mkdir(parents=True,exist_ok=False)
    series=json.loads(series_path.read_text());cases={}
    for c in series['cases']:
        cfg=c['configuration']
        if cfg['age_type']!='2' or float(cfg['age_temp'])<25:continue
        path=series_path.parent/c['capacity']['path']
        if digest(path)!=c['capacity']['output_sha256']:raise ValueError('Prepared capacity source changed')
        rows=list(csv.DictReader(path.open()))
        q=np.array([float(r['positive_charge_ah']) for r in rows]);d=np.array([float(r['discharged_charge_ah']) for r in rows])
        t=np.array([float(r['timestamp_s']) for r in rows]);cap=np.array([float(r['capacity_ah']) for r in rows])
        q-=q[0];d-=d[0];loss=q-d
        cases[c['cell_id']]=dict(split=c['split'],configuration=cfg,source=str(path),source_sha256=digest(path),
            timestamp_s=t.tolist(),days=((t-t[0])/86400).tolist(),accepted_charge_ah=q.tolist(),discharged_charge_ah=d.tolist(),
            charge_imbalance_ah=loss.tolist(),capacity_loss_ah=(cap[0]-cap).tolist(),
            final_coulomb_inefficiency_fraction=float(loss[-1]/q[-1]) if q[-1]>0 else None,
            interval_imbalance_min_ah=float(np.min(np.diff(loss))),
            end_difference_from_capacity_loss_ah=float(loss[-1]-(cap[0]-cap[-1])))
    save(output/'report.json',dict(cases=cases,source_series_sha256=digest(series_path),code_sha256=digest(Path(__file__)),
        reference='Prepared capacity measurements: source cyc_condition=CHECKUP_RT, cyc_charged=0; same empty cutoff branch',
        interpretation='Net accepted minus discharged charge between comparable empty checkups; independent of choosing a microscopic degradation mechanism',
        limitations='Source cumulative charge counters rounded to .01 Ah; interval differences can be noisy/negative. Loss may include side reactions, current offsets and endpoint changes; not all may be reaction heat. Existing fit/development partition retained.',
        final_validation_opened=False,parameters_fitted=False))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(dict(cells=len(cases),median_final_inefficiency_fraction=float(np.median([r['final_coulomb_inefficiency_fraction'] for r in cases.values() if r['final_coulomb_inefficiency_fraction'] is not None])),
        median_loss_minus_capacity_loss_ah=float(np.median([r['end_difference_from_capacity_loss_ah'] for r in cases.values()])))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('series',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();audit(a.series,a.output)
