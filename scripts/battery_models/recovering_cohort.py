"""Isolated age-dependent recovery hypothesis; not an installed material law."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from scipy.special import expit


class Cohort:
    def __init__(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_name('recovering_cohort_kernel.cpp')
        copied=folder/source.name;copied.write_bytes(source.read_bytes())
        library=folder/'recovering_cohort.so'
        result=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (folder/'build.log').write_text(result.stdout+result.stderr);result.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()));self.run=self.library.recovering_cohort_history
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,pointer,pointer,ctypes.c_double,pointer,pointer,pointer]
        self.run.restype=ctypes.c_int

    def integrate(self,p,dt,charge,calendar,fixation,recovery,*,rate,shared_calendar=True,tolerance=1e-8):
        dt,charge,calendar,fixation,recovery=[np.ascontiguousarray(x,dtype=float) for x in (dt,charge,calendar,fixation,recovery)]
        if dt.ndim!=1 or any(x.shape!=dt.shape for x in (charge,calendar,fixation,recovery)):
            raise ValueError('Shared one-dimensional forcing grid required')
        if any(not np.isfinite(x).all() for x in (dt,charge,calendar,fixation,recovery)) or np.any(dt<=0) or np.any(charge<0) or np.any(calendar<0) or np.any(fixation<=0) or np.any(recovery<=0):
            raise ValueError('Finite nonnegative forcing and positive clocks required')
        if not np.isfinite([rate,tolerance]).all() or rate<0 or tolerance<=0:raise ValueError('Invalid cohort rate or tolerance')
        p=np.asarray(p);co=np.array([*np.exp(p[:3]),expit(p[4]),np.exp(-p[5]),p[22],0.,p[31],float(shared_calendar),p[23],np.exp(p[24]),rate])
        if not np.isfinite(co).all() or np.any(co<0) or np.any(co[[0,2,4]]<=0) or co[7]<1:raise ValueError('Invalid kinetic coefficients')
        persistent=np.empty(len(dt)+1);young=np.empty_like(persistent);old=np.empty_like(persistent)
        code=self.run(len(dt),dt,charge,calendar,fixation,recovery,co,tolerance,persistent,young,old)
        if code:raise ValueError(f'Recovering cohort integration failed: {code}')
        return dict(persistent=persistent,young=young,mature=old,labile=young+old,available=1-persistent-young-old)
