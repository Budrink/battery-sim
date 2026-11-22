"""Isolated distributed recovery hypothesis, not an installed material law.

All generation enters three labile cohorts with fixed weights (1/4,1/2,1/4).
Their lifetimes are tau*exp(-width,0,width); fixation probability is shared.
Zero width reproduces the inherited two-state equations. P is irreversible;
recovery returns availability, never charge or heat. Width is a material
coefficient, not a separate clock or correction for each experiment.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from .thermal_maturation import IntegrationLimitError


class Spectrum:
    def __init__(self, folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_name('recovery_spectrum_kernel.cpp')
        copied=folder/source.name;copied.write_bytes(source.read_bytes())
        library=folder/'recovery_spectrum.so'
        build=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (folder/'build.log').write_text(build.stdout+build.stderr);build.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()))
        self.run=self.library.recovery_spectrum_history
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,*([pointer]*7),ctypes.c_double,pointer]
        self.run.restype=ctypes.c_int

    def integrate(self,p,dt,charge,calendar,fixation,recovery,*,width,
                  shared_calendar=True,tolerance=1e-8,initial=None):
        arrays=[np.ascontiguousarray(x,dtype=float) for x in (dt,charge,calendar,fixation,recovery)]
        dt,charge,calendar,fixation,recovery=arrays
        if dt.ndim!=1 or any(x.shape!=dt.shape for x in arrays):
            raise ValueError('Shared one-dimensional forcing grid required')
        if (any(not np.isfinite(x).all() for x in arrays) or np.any(dt<=0)
                or np.any(charge<0) or np.any(calendar<0) or np.any(fixation<=0) or np.any(recovery<=0)):
            raise ValueError('Finite nonnegative forcing and positive clocks required')
        if not np.isfinite([width,tolerance]).all() or not 0<=width<=np.log(100) or tolerance<=0:
            raise ValueError('Unsupported spectrum width or tolerance')
        p=np.asarray(p,dtype=float)
        if p.ndim!=1 or len(p)<32 or not np.isfinite(p).all():raise ValueError('Invalid parameter vector')
        co=np.array([*np.exp(p[:3]),expit(p[4]),np.exp(-p[5]),p[22],0.,p[31],float(shared_calendar),p[23],np.exp(p[24]),width])
        if not np.isfinite(co).all() or np.any(co<0) or np.any(co[[0,2,4]]<=0) or co[7]<1:
            raise ValueError('Invalid kinetic coefficients')
        initial=np.ascontiguousarray(np.zeros(4) if initial is None else initial,dtype=float)
        if initial.shape!=(4,) or not np.isfinite(initial).all() or np.any(initial<0) or initial.sum()>1:
            raise ValueError('Invalid initial finite stocks')
        output=np.empty(4*(len(dt)+1))
        code=self.run(len(dt),dt,charge,calendar,fixation,recovery,co,initial,tolerance,output)
        if code in (3,4):raise IntegrationLimitError(code)
        if code:raise ValueError(f'Recovery spectrum integration failed: {code}')
        output=output.reshape(-1,4);persistent=output[:,0];labile=output[:,1:].sum(axis=1)
        return dict(persistent=persistent,labile=labile,available=1-persistent-labile,cohorts=output[:,1:])
