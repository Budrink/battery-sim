"""Energy ledger of a physical, fixed-capacitance polarization branch.

Positive current charges. Input current is linear between source timestamps.
Electrical work entering R||C is split into resistor heat and capacitor energy;
I*Vp must never be used directly as a dissipative thermal source.
"""
import numpy as np


def ledger(time_s, current_a, voltage_v, resistance_ohm, tau_s, interpolation='linear'):
    if not np.isscalar(resistance_ohm) or not np.isscalar(tau_s) or resistance_ohm<=0 or tau_s<=0:
        raise ValueError('Positive scalar R/tau required')
    return _account(time_s, current_a, voltage_v, resistance_ohm, tau_s/resistance_ohm, interpolation)


def variable_resistance(time_s, current_a, resistance_ohm, capacitance_f, initial_v=0., interpolation='linear'):
    """Exact linear-input RC states with interval R and a fixed physical C.

    Changing R cannot instantaneously change capacitor voltage or energy.
    Temperature interpolation / interval refinement is the caller's concern.
    """
    t = np.asarray(time_s, dtype=float)
    i = np.asarray(current_a, dtype=float)
    r = np.asarray(resistance_ohm, dtype=float)
    if t.ndim!=1 or len(t)<2 or i.shape!=t.shape or r.shape!=(len(t)-1,):
        raise ValueError('One resistance per interval and synchronized current required')
    if not np.isfinite(capacitance_f) or capacitance_f<=0 or not np.isfinite(initial_v):
        raise ValueError('Positive fixed capacitance and finite initial state required')
    if not all(np.isfinite(a).all() for a in (t,i,r)) or np.any(r<=0) or np.any(np.diff(t)<0):
        raise ValueError('Finite forward inputs and positive resistance required')
    if interpolation not in ('linear','right_hold'):
        raise ValueError('Unknown current interpolation')
    dt = np.diff(t); x = dt/(r*capacitance_f)
    decay = np.exp(-x); gain = -np.expm1(-x)
    right = np.ones_like(x)
    moving = x>0
    right[moving] += np.expm1(-x[moving])/x[moving]
    # Stable ramp coefficient for very short electrical intervals.
    small = x<1e-4; z=x[small]
    right[small] = z/2-z*z/6+z**3/24-z**4/120
    v = np.empty_like(t); v[0] = initial_v
    forcing = r*(gain*i[1:] if interpolation=='right_hold' else (gain-right)*i[:-1]+right*i[1:])
    for k in range(len(dt)):
        v[k+1] = decay[k]*v[k]+forcing[k]
    result = _account(t,i,v,r,capacitance_f,interpolation)
    result['voltage_v'] = v
    return result


def _account(time_s, current_a, voltage_v, resistance_ohm, capacitance_f, interpolation):
    t,i,v=map(lambda x:np.asarray(x,dtype=float),(time_s,current_a,voltage_v))
    if t.ndim!=1 or i.shape!=t.shape or v.shape!=t.shape or len(t)<2:
        raise ValueError('Synchronized RC history required')
    dt=np.diff(t)
    resistance_ohm=np.broadcast_to(np.asarray(resistance_ohm,dtype=float),dt.shape)
    if np.any(resistance_ohm<=0) or capacitance_f<=0 or not np.isfinite(capacitance_f) or not all(np.isfinite(x).all() for x in (t,i,v,resistance_ohm)):
        raise ValueError('Positive finite R/C and finite histories required')
    tau_s=resistance_ohm*capacitance_f
    if np.any(dt<0):raise ValueError('Time moves backwards')
    if interpolation not in ('linear','right_hold'):
        raise ValueError('Unknown current interpolation')
    start_i=i[1:] if interpolation=='right_hold' else i[:-1]
    slope=np.zeros_like(dt) if interpolation=='right_hold' else np.divide(np.diff(i),dt,out=np.zeros_like(dt),where=dt>0)
    x=dt/tau_s;e=np.exp(-x)
    m0=-tau_s*np.expm1(-x)
    # First exponential moment, with cancellation-free small-x expansion.
    m1=tau_s**2*(-np.expm1(-x)-x*e)
    small=x<.01;z=x[small]
    m1[small]=tau_s[small]**2*z*z*(.5-z/3+z*z/8-z**3/30+z**4/144-z**5/840)
    a=resistance_ohm*(start_i-slope*tau_s)
    b=resistance_ohm*slope
    c=v[:-1]-a
    gain=-np.expm1(-x)
    ramp=np.divide(x-gain,x,out=np.zeros_like(x),where=x>0)
    tiny=x<1e-4;z=x[tiny]
    ramp[tiny]=z/2-z*z/6+z**3/24-z**4/120
    expected=v[:-1]*e+resistance_ohm*(start_i*gain+slope*dt*ramp)
    mismatch=float(np.max(abs(expected-v[1:])))
    if mismatch>1e-8:
        raise ValueError('RC state does not solve the declared current law')
    work=start_i*a*dt+(start_i*b+slope*a)*dt**2/2+slope*b*dt**3/3+c*(start_i*m0+slope*m1)
    heat=(a*a*dt+a*b*dt**2+b*b*dt**3/3+2*c*(a*m0+b*m1)-c*c*tau_s*np.expm1(-2*x)/2)/resistance_ohm
    # At short dt/tau the expanded ramp solution subtracts terms proportional
    # to (tau/dt)^2. Integrate the stable voltage itself instead. Eight-point
    # Gauss is effectively exact for the exponential on x <= .1, while long
    # intervals retain the analytical moments above (including boundary layers).
    short=x<=.1
    if np.any(short):
        points,weights=np.polynomial.legendre.leggauss(8)
        h=np.zeros(np.count_nonzero(short));w=h.copy()
        for f,weight in zip((points+1)/2,weights/2):
            z=f*x[short];g=-np.expm1(-z)
            rg=np.divide(z-g,z,out=np.zeros_like(z),where=z>0)
            small=z<1e-4;zz=z[small]
            rg[small]=zz/2-zz*zz/6+zz**3/24-zz**4/120
            voltage=v[:-1][short]*np.exp(-z)+resistance_ohm[short]*(start_i[short]*g+slope[short]*dt[short]*f*rg)
            h+=weight*dt[short]*voltage**2/resistance_ohm[short]
            w+=weight*dt[short]*(start_i[short]+slope[short]*dt[short]*f)*voltage
        heat[short]=h;work[short]=w
    capacitor=.5*capacitance_f*v*v
    residual=work-heat-np.diff(capacitor)
    if np.min(heat)<-1e-7:
        raise ValueError('Negative RC dissipation beyond numerical precision')
    return dict(branch_work_j=work,resistor_heat_j=heat,capacitor_energy_j=capacitor,
                residual_j=residual,state_max_error_v=mismatch)
