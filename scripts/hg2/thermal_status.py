"""Atomic publication for the native HG2 thermal monitor."""
import json
import numpy as np


def publish(folder, *, status, stage, cases, assessment, parameters=None):
    state=dict(kind='thermal',status=status,stage=stage,cases=cases,assessment=assessment,
               model='Physical cylinder: contents 35.6 J/K + steel 3.215 J/K; finite anisotropic conduction and contents contact.',
               holdout='No chemical/aging promotion from thermal checks',parameters=parameters or {})
    temporary=folder/'status.json.tmp'
    temporary.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
    temporary.replace(folder/'status.json')


def case(network, times, temperature, current, bath, name, description, measured=None):
    # Bound UI payload independently from the resolution used in fitting.
    ids=np.unique(np.r_[np.arange(0,len(times),max(1,len(times)//2000)),len(times)-1]).astype(int)
    d=dict(id=name,description=description,time_s=np.asarray(times)[ids].tolist(),
           current_a=np.asarray(current)[ids].tolist(),bath_c=(np.asarray(bath)[ids]-273.15).tolist(),
           core_c=(network.face(temperature,'HG2')[ids]-273.15).tolist(),
           shell_side_c=(network.face(temperature,'HG2:case:+x')[ids]-273.15).tolist(),
           shell_bottom_c=(network.face(temperature,'HG2:case:-z')[ids]-273.15).tolist(),
           predicted_c=(network.sensor(temperature)[ids]-273.15).tolist())
    if measured is not None:d['measured_c']=(np.asarray(measured)[ids]-273.15).tolist()
    return d
