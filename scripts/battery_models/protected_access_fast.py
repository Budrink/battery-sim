"""Explicitly built offline accelerator, qualified against the SciPy reference."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .reversible_aging_pair import weighted_exposure


class Simulator:
    def __init__(self,folder,damage_dependent=True):
        self.damage_dependent=damage_dependent
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        source=Path(__file__).with_name('protected_access_kernel.cpp')
        copied=folder/source.name
        copied.write_bytes(source.read_bytes())
        library=folder/'protected_access.so'
        result=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],
                              capture_output=True,text=True,check=True)
        (folder/'build.log').write_text(result.stdout+result.stderr)
        self.library=ctypes.CDLL(str(library.resolve()))
        self.run=self.library.protected_history
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,ctypes.c_double,pointer,pointer]
        self.run.restype=ctypes.c_int

    def __call__(self,p,case,reversible=True,subdivisions=1):
        a,b,d0=np.exp(p[:3]);beta=float(p[3])
        kappa,tau=np.exp(p[4:6]) if reversible else (0.,1.)
        positive=np.ascontiguousarray(weighted_exposure(case,beta))
        absolute=np.ascontiguousarray(weighted_exposure(case,beta,True))
        dt=np.ascontiguousarray(np.diff(case['edges']))
        coefficients=np.array([a,b,d0,kappa,1/tau,float(self.damage_dependent)],dtype=np.float64)
        if not np.all(np.isfinite(coefficients)) or not np.all(coefficients>=0) or d0<=0:
            raise ValueError('Invalid constitutive coefficients')
        if not np.all(np.isfinite(dt)) or not np.all(dt>0):raise ValueError('Forward time required')
        d=np.empty(len(dt)+1);block=np.empty_like(d)
        code=self.run(len(dt),dt,positive,absolute,coefficients,1e-10/subdivisions,d,block)
        if code:raise ValueError(f'Protected stock integration failed: {code}')
        healthy=1-d;available=healthy-block
        x=np.divide(block,healthy,out=np.zeros_like(block),where=healthy>0)
        positions=case['positions']
        return dict(prediction=available[positions]/available[positions[0]],damage=d,
            blocked=x,blocked_stock=block,available=available,healthy=healthy,
            reference_damage=d[positions],reference_blocked=x[positions],
            absolute_weighted_dose=float(absolute.sum()))
