"""Shared capacity scores and monitor serialization for HG2 response models."""
import numpy as np


def scores(predict,model,cases,masks=None):
    rows={}
    for c in cases:
        m=c['days']>0 if masks is None else masks[c['id']]
        if not m.any():continue
        e=(predict(model,c)-c['capacity']/c['initial_capacity'])[m]
        rows[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(e*e))),max_fraction=float(max(abs(e))))
    return dict(cases=rows,aggregate={role:float(np.sqrt(np.mean([v['rmse_fraction']**2 for v in rows.values() if v['split']==role])))
        for role in {v['split'] for v in rows.values()}})


def curves(predict,model,cases):
    result=[]
    for c in cases:
        pred=predict(model,c)*c['initial_capacity'];err=pred-c['capacity']
        result.append(dict(id=c['id'],split=c['split'],configuration=c['configuration'],days=c['days'].tolist(),
            nominal_charges=c['nominal_charges'].tolist(),measured=c['capacity'].tolist(),predicted=pred.tolist(),
            error_ah=err.tolist(),capacity_rmse_ah=float(np.sqrt(np.mean(err[1:]**2))),
            pulse_days=[],measured_mohm=[],predicted_mohm=[],measured_1s_mohm=[],resistance_rmse_mohm=0.))
    return result
