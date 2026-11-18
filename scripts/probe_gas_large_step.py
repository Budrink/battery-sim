#!/usr/bin/env python3
"""Research only: nonlinear gas moment closures, no production solver changes.

Four volumes; ideal gas, orifice pressure flow, two positive crossing fluxes,
cp*T advected enthalpy and optional immobile LTE capacity. This is the
infinitesimal-parcel mean model, NOT the full finite-parcel Boltzmann process.
Every candidate applies an interval operator once; coefficient iterations are
algebraic solves, not extra physical timesteps / Kawasaki sweeps.
"""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import root, least_squares
from scipy.special import roots_jacobi


class Fixture:
    cv_r = 1000. / 287.
    gamma = 1. + 1. / cv_r
    sonic = gamma * (2. / (gamma + 1.)) ** ((gamma + 1.) / (gamma - 1.))
    critical = (2. / (gamma + 1.)) ** (gamma / (gamma - 1.))

    def __init__(self, name, temperature, pressure, capacity=0., volumes=None, blocked=False):
        self.name = name
        self.v = np.ones(4) if volumes is None else np.array(volumes, dtype=float)
        self.cs = np.broadcast_to(np.asarray(capacity, dtype=float), (4,)).copy()
        theta = np.array(temperature) / 300.
        mass = np.array(pressure) * self.v / theta
        self.initial = np.r_[mass, (mass + self.cs) * theta]
        # A=1e-8 m2, Cd=.7, Vref=1e-7 m3, Tref=300 K.
        self.k = .7 * .1 * np.sqrt(287. * 300.)
        self.edges = [(0, 1), (2, 3)] if blocked else [(0, 1), (1, 2), (2, 3)]
        self.calls = 0

    def observables(self, y):
        temperature = y[4:] / (y[:4] + self.cs)
        return temperature * 300., y[:4] * temperature / self.v

    def pressure_squared(self, y):
        if not np.all(np.isfinite(y)) or np.min(y)<=0:
            raise ValueError("Invalid algebraic state")
        m, e = y[:4], y[4:]
        t = e / (m + self.cs)
        p = m * t / self.v
        values=[]
        for i,j in self.edges:
            hi,lo=(i,j) if p[i]>=p[j] else (j,i)
            ratio=p[lo]/p[hi]
            if ratio<=self.critical:
                f2=self.sonic
            else:
                lr=np.log(ratio)
                f2=(2.*self.gamma/(self.gamma-1.)*np.exp(2./self.gamma*lr)*
                    (-np.expm1((self.gamma-1.)/self.gamma*lr)))
            values.append((1. if hi==i else -1.)*p[hi]**2*f2/t[hi])
        return np.array(values)

    def generator(self, y, fluxes=None):
        m, e = y[:4], y[4:]
        if not np.all(np.isfinite(y)) or np.min(m) <= 0 or np.min(e) <= 0:
            raise ValueError("Nonpositive nonlinear iterate")
        t = e / (m + self.cs)
        mass = np.zeros((4, 4)); energy = np.zeros((4, 4))
        if fluxes is None:
            square=self.pressure_squared(y)
            fluxes=self.k*np.sign(square)*np.sqrt(abs(square))
        for (i, j), q in zip(self.edges,fluxes):
            # Infinitesimal specific entropy, same enthalpy and ideal-gas S
            # as the production parcel law. No pressure deadband or q limiter.
            def accepted(a, b):
                ds = (self.cv_r * np.log(t[b] / t[a]) +
                      np.log((self.v[b] / m[b]) / (self.v[a] / m[a])) +
                      (self.cv_r + 1.) * (t[a] / t[b] - 1.))
                return np.exp(min(0., ds))
            thermal_i = self.k / self.v[i] * np.sqrt(t[i] * self.sonic)
            thermal_j = self.k / self.v[j] * np.sqrt(t[j] * self.sonic)
            exchange = np.sqrt(m[i] * thermal_i * accepted(i, j) *
                               m[j] * thermal_j * accepted(j, i))
            large = .5 * np.hypot(q, 2. * exchange) + .5 * abs(q)
            small = exchange * exchange / large if large else 0.
            ab, ba = (large, small) if q >= 0 else (small, large)
            for a, b, flux in ((i, j, ab), (j, i, ba)):
                rate = flux / m[a]
                heat_rate = self.gamma * flux / (m[a] + self.cs[a])
                mass[b, a] += rate; mass[a, a] -= rate
                energy[b, a] += heat_rate; energy[a, a] -= heat_rate
        return mass, energy

    def derivative(self, _, y):
        self.calls += 1
        if self.calls > 200000:
            raise RuntimeError("Reference evaluation budget exceeded")
        m, e = self.generator(y)
        return np.r_[m @ y[:4], e @ y[4:]]

    def stage_jacobian(self, z):
        """Local derivatives, before multiplication by the temporal tableau.

        Only 8 inventories and the incident face flows enter one stage. Dense
        finite differencing of the entire space-time residual repeated the
        same physics once for EVERY unknown of EVERY stage. These derivatives
        leave the constitutive law unchanged, including choked flow and the
        Boltzmann kink. No difference quotient of sqrt(abs(dp)) is needed.
        """
        y = np.exp(z[:8]); m, e = y[:4], y[4:]
        t = e/(m+self.cs); p = m*t/self.v
        width = len(z)
        lm = np.zeros((4, width)); lt = np.zeros_like(lm)
        for i in range(4):
            lm[i, i] = 1.
            lt[i, i] = -m[i]/(m[i]+self.cs[i])
            lt[i, i+4] = 1.
        lp = lm+lt
        rhs = np.zeros((8, width)); constraints = np.zeros((len(self.edges), width))
        for edge, (i, j) in enumerate(self.edges):
            q = self.k*z[8+edge]
            dq = np.zeros(width); dq[8+edge] = self.k
            ds = [] ; dds = []
            for a, b in ((i, j), (j, i)):
                entropy = self.cv_r*np.log(t[b]/t[a])+np.log((self.v[b]/m[b])/(self.v[a]/m[a]))
                entropy += (self.cv_r+1.)*(t[a]/t[b]-1.)
                ds.append(min(0., entropy))
                derivative = ((self.cv_r+1.)*t[a]/t[b]-self.cv_r)*(lt[a]-lt[b])+lm[a]-lm[b]
                dds.append(derivative if entropy < 0 else np.zeros(width))
            exchange = self.k*np.sqrt(m[i]*m[j]/(self.v[i]*self.v[j])*self.sonic*
                                      np.sqrt(t[i]*t[j])*np.exp(ds[0]+ds[1]))
            log_exchange = .5*(lm[i]+lm[j]+.5*(lt[i]+lt[j])+dds[0]+dds[1])
            hyp = np.hypot(q, 2.*exchange)
            large = .5*(hyp+abs(q)); small = exchange*(exchange/large)
            sign = 1. if q >= 0 else -1.
            dl = .5*(q/hyp+sign)*dq+2.*exchange*exchange/hyp*log_exchange
            ds_small = small*(2.*log_exchange-dl/large)
            ab, ba, dab, dba = (large, small, dl, ds_small) if q >= 0 else (small, large, ds_small, dl)
            # The two accepted crossing fluxes cancel exactly in dm/dt.
            rhs[i] -= dq; rhs[j] += dq
            heat = self.gamma*(t[i]*(dab+ab*lt[i])-t[j]*(dba+ba*lt[j]))
            rhs[i+4] -= heat; rhs[j+4] += heat
            hi, lo = (i, j) if p[i] >= p[j] else (j, i)
            ratio = p[lo]/p[hi]
            if ratio <= self.critical:
                f2, df2 = self.sonic, 0.
            else:
                r1 = ratio**(2./self.gamma); r2 = ratio**((self.gamma+1.)/self.gamma)
                factor = 2.*self.gamma/(self.gamma-1.)
                f2 = factor*(r1-r2)
                df2 = factor*(2./self.gamma*r1-(self.gamma+1.)/self.gamma*r2)
            square_derivative = (1. if hi == i else -1.)*p[hi]**2/t[hi]*(
                f2*(2.*lp[hi]-lt[hi])+df2*(lp[lo]-lp[hi]))
            constraints[edge] = -square_derivative
            constraints[edge, 8+edge] += 2.*abs(z[8+edge])
        return rhs, constraints


def exponential(fixture, y, dt, iterations):
    guess = y
    for iteration in range(iterations):
        sample = y if iteration == 0 else .5 * (y + guess)
        mass, energy = fixture.generator(sample)
        guess = np.r_[expm(dt * mass) @ y[:4], expm(dt * energy) @ y[4:]]
    return guess


def backward(fixture, y, dt):
    # Positive variables represented in logarithms. This is a diagnostic
    # nonlinear reference candidate, NOT a resurrected production CPU branch.
    scale = np.r_[np.full(4, sum(y[:4]) / 4.), np.full(4, sum(y[4:]) / 4.)]
    def residual(log_y):
        v = np.exp(log_y)
        return (v - y - dt * fixture.derivative(0., v)) / scale
    predictor = exponential(fixture, y, dt, 1)
    answer = root(residual, np.log(predictor), method="hybr", options={"xtol": 1e-9, "maxfev": 400})
    error = np.max(np.abs(residual(answer.x)))
    if not np.isfinite(error) or error > 1e-7:
        raise RuntimeError(f"Implicit residual {error:g}: {answer.message}")
    return np.exp(answer.x)


@lru_cache(maxsize=16)
def radau_tableau(stages):
    """Stable, cached integration of Lagrange basis (no monomial expansion).

    The old poly1d construction loses digits as stage count grows. Gaussian
    quadrature integrates this degree stages-1 polynomial exactly, apart from
    roundoff, and the barycentric form avoids ill-conditioned coefficients.
    """
    c = np.r_[(roots_jacobi(stages-1, 1., 0.)[0]+1.)/2., 1.] if stages > 1 else np.ones(1)
    weight = np.ones(stages)
    for j in range(stages):
        weight[j] = 1. / np.prod(c[j]-np.delete(c, j))
    x, w = np.polynomial.legendre.leggauss((stages+1)//2)
    a = np.zeros((stages, stages))
    for i, ci in enumerate(c):
        points = ci * (x+1.)/2.
        for point, quadrature_weight in zip(points, w):
            distance = point-c
            coincident = np.flatnonzero(distance == 0.)
            if len(coincident):
                basis = np.eye(stages)[coincident[0]]
            else:
                basis = weight/distance
                basis /= sum(basis)
            a[i] += .5*ci*quadrature_weight*basis
    if max(abs(a.sum(axis=1)-c)) > 1e-13 or np.min(a[-1]) <= 0:
        raise ValueError("Invalid Radau tableau")
    c.setflags(write=False); a.setflags(write=False)
    return c, a


def collocation(fixture, y, dt, stages, diagnostics=None, *, analytic_jacobian=True, time_power=1,
                bridge_diagnostics=False):
    # Radau IIA on ONE interval, with face fluxes as algebraic unknowns.
    # q*|q|=orifice_squared(dp) is smooth at dp=0; directly differentiating
    # sqrt(|dp|) in a pressure Newton solve creates the singular Jacobian.
    # No pressure deadband, minimum pressure gap or modified channel law.
    c,base_a=radau_tableau(stages)
    # t = dt*s**p resolves the initial pressure boundary layer without more
    # MC sweeps or physical subintervals. dy/ds = dt*p*s**(p-1)*f(y).
    # p=1 is the original uniformly mapped collocation interval.
    if time_power not in (1,2,3):raise ValueError("Unsupported time map")
    a=base_a*(time_power*c**(time_power-1))[None,:]
    width=8+len(fixture.edges)
    scale=np.r_[np.full(4,sum(y[:4])/4),np.full(4,sum(y[4:])/4)]
    pressure_scale=max(fixture.observables(y)[1])**2
    predictor = None
    if stages>1:
        try:
            predictor = collocation(fixture,y,dt,1)
        except (ValueError, RuntimeError, FloatingPointError):
            # The backward-Euler predictor is only a starting guess, not an
            # acceptance condition for the high-order interval equations.
            predictor = exponential(fixture,y,dt,1)
    start=[]
    for ci in c**time_power:
        v=(1.-ci)*y+ci*predictor if predictor is not None else exponential(fixture,y,ci*dt,1)
        squared=fixture.pressure_squared(v)
        start.append(np.r_[np.log(v),np.sign(squared)*np.sqrt(abs(squared))])
    def evaluate(z, return_state=False):
        z=z.reshape(stages,width)
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            values=np.exp(z[:,:8])
        f=[];flow_residual=[]
        for v,zi in zip(values,z):
            m,e=fixture.generator(v,fixture.k*zi[8:])
            f.append(np.r_[m@v[:4],e@v[4:]])
            flow_residual.append((zi[8:]*abs(zi[8:])-fixture.pressure_squared(v))/pressure_scale)
        rhs=np.asarray(f)
        if return_state:
            # Reconstruct via balanced face fluxes, not normalized inventories.
            return y+dt*(a[-1]@rhs)
        return np.c_[(values-y-dt*(a@rhs))/scale,np.array(flow_residual)].ravel()
    def jacobian(z):
        values = z.reshape(stages,width)
        result = np.zeros((stages,width,stages,width))
        for j, zj in enumerate(values):
            rhs, constraints = fixture.stage_jacobian(zj)
            for i in range(stages):
                result[i,:8,j,:] = -dt*a[i,j]*rhs/scale[:,None]
            result[j,:8,j,:8] += np.diag(np.exp(zj[:8])/scale)
            result[j,8:,j,:] = constraints/pressure_scale
        return result.reshape(stages*width,stages*width)
    start=np.array(start).ravel()
    try:
        answer=root(evaluate,start,jac=jacobian if analytic_jacobian else None,
                    method="hybr",options={"xtol":1e-9,"maxfev":3000})
        residual=max(abs(evaluate(answer.x)))
    except (ValueError, FloatingPointError):
        answer=None; residual=float("inf")
    if not np.isfinite(residual) or residual>1e-8:
        # Trust region limits algebraic solver proposals only. It does NOT
        # clip accepted physical mass/energy/pressure or modify the law.
        lower=np.tile(np.r_[np.log(scale*1e-12),np.full(len(fixture.edges),-np.inf)],stages)
        upper=np.tile(np.r_[np.log(scale*4.*1.0001),np.full(len(fixture.edges),np.inf)],stages)
        answer=least_squares(evaluate,start,jac=jacobian if analytic_jacobian else "2-point",
                             bounds=(lower,upper),max_nfev=400,
                             xtol=1e-11,ftol=1e-11,gtol=1e-11)
        residual=max(abs(evaluate(answer.x)))
        if residual>1e-8:
            # Near equal pressure, the derivative of q*abs(q) vanishes. A
            # small least-squares gradient can then stop BEFORE the equations
            # are satisfied. Refine the same algebraic interval, keeping the
            # physical residual criterion; do not clip q or reduce the step.
            answer=least_squares(evaluate,answer.x,jac=jacobian if analytic_jacobian else "2-point",
                                 bounds=(lower,upper),max_nfev=400,
                                 xtol=1e-14,ftol=None,gtol=None)
            residual=max(abs(evaluate(answer.x)))
    if not np.isfinite(residual) or residual>1e-8:
        raise RuntimeError(f"Collocation{stages} residual {residual:g}, calls {answer.nfev}")
    result=evaluate(answer.x,True)
    if min(result)<=0:raise RuntimeError("Collocation reconstructed nonpositive inventory")
    if diagnostics is not None:
        values=answer.x.reshape(stages,width)
        generators=[fixture.generator(np.exp(z[:8]),fixture.k*z[8:]) for z in values]
        matrices=[]; face_operators=[]; continuity_error=0.
        for field in range(2):
            block=np.zeros((stages*4,stages*4))
            for i in range(stages):
                for j in range(stages):
                    block[i*4:(i+1)*4,j*4:(j+1)*4]=(np.eye(4) if i==j else 0.)-dt*a[i,j]*generators[j][field]
            response=np.linalg.solve(block,np.tile(np.eye(4),(stages,1)))
            transition=np.eye(4)
            for j in range(stages):
                transition+=dt*a[-1,j]*generators[j][field]@response[j*4:(j+1)*4]
            matrices.append(transition)
            face=np.zeros((len(fixture.edges),4))
            for j in range(stages):
                g=generators[j][field]; x=response[j*4:(j+1)*4]
                for k,(source,dest) in enumerate(fixture.edges):
                    face[k]+=dt*a[-1,j]*(g[dest,source]*x[source]-g[source,dest]*x[dest])
            divergence=np.zeros((4,4))
            for k,(source,dest) in enumerate(fixture.edges):
                divergence[source]-=face[k];divergence[dest]+=face[k]
            continuity_error=max(continuity_error,float(np.max(abs(transition-np.eye(4)-divergence))))
            face_operators.append(face)
        diagnostics.update(algebraic_evaluations=int(answer.nfev), residual=float(residual),
            time_map_power=time_power,physical_stage_fraction=(c**time_power).tolist(),
            min_transition_probability=float(min(np.min(p) for p in matrices)),
            max_transition_column_error=float(max(np.max(abs(p.sum(axis=0)-1)) for p in matrices)),
            mass_operator=matrices[0].tolist(), energy_operator=matrices[1].tolist(),
            edges=fixture.edges, mass_face_operator=face_operators[0].tolist(),
            energy_face_operator=face_operators[1].tolist(),
            max_mean_face_continuity_error=continuity_error,
            operator_reconstruction_error=float(max(np.max(abs(matrices[k]@y[4*k:4*k+4]-result[4*k:4*k+4]))/sum(y[4*k:4*k+4]) for k in range(2))))
        if bridge_diagnostics:
            from gas_interval_bridge import collocation_bridge
            for field, name in enumerate(('mass', 'energy')):
                bridge = collocation_bridge([g[field] for g in generators], a, fixture.edges, dt)
                if np.max(abs(bridge['signed'].sum(axis=1)-face_operators[field])) > 1e-9:
                    raise RuntimeError('Bridge does not reproduce integrated physical face flux')
                diagnostics[name+'_bridge'] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                                               for key, value in bridge.items()}
    return result


def dae_reference(fixture, times, tolerance):
    """Adaptive step-doubling reference ONLY; not the one-interval candidate."""
    state=fixture.initial.copy();t=0.;h=.02/fixture.k;results=[]
    started=time.monotonic();steps=0
    for target in times:
        while t<target-1e-14:
            if time.monotonic()-started>120 or steps>2000:
                raise RuntimeError("DAE reference budget exceeded")
            h=min(h,target-t);steps+=1
            if h<1e-12:raise RuntimeError("DAE reference collapsed timestep")
            try:
                one=collocation(fixture,state,h,3)
                middle=collocation(fixture,state,h/2,3)
                two=collocation(fixture,middle,h/2,3)
                error=max(abs(one-two)/np.maximum(abs(two),1e-12))
            except (ValueError,RuntimeError,FloatingPointError):
                h*=.5;continue
            if error<tolerance:
                state=two;t+=h
            h*=min(2.,max(.25,.8*(tolerance/max(error,1e-30))**(1./6.)))
        results.append(state.copy())
    return np.array(results).T


def run(out, selected, conductance_scale=1., reference_method="radau", methods=None):
    out.mkdir(parents=True, exist_ok=False)
    fixtures = [
        Fixture("pressure", [300]*4, [4, 1, 1, 1]),
        Fixture("hot_equal_pressure", [873.15, 298.15, 298.15, 298.15], [1]*4),
        Fixture("hot_LTE", [873.15, 298.15, 298.15, 298.15], [1]*4, capacity=100.),
        Fixture("unequal_volumes", [600, 400, 300, 300], [3, 1, 1, 1], volumes=[.5, 1, 2, 4]),
        Fixture("blocked", [873.15, 298.15, 298.15, 298.15], [4, 1, 1, 1], blocked=True),
    ]
    with (out / "results.jsonl").open("w") as log:
        def record(value):
            line = json.dumps(value, allow_nan=False)
            print(line, flush=True); log.write(line + "\n"); log.flush()
        for f in fixtures:
            if selected and f.name != selected: continue
            f.k*=conductance_scale
            before = time.monotonic()
            times = np.array([.005, .025, .1, .2])
            try:
                references = []
                for rtol in (1e-6, 1e-8):
                    f.calls = 0
                    if reference_method=="dae":
                        references.append(dae_reference(f,times,rtol))
                    else:
                        solution = solve_ivp(f.derivative, (0., times[-1]), f.initial,
                            method="Radau", rtol=rtol, atol=rtol*.01, t_eval=times)
                        if not solution.success: raise RuntimeError(solution.message)
                        references.append(solution.y)
                difference = np.max(np.abs(references[1]-references[0]) / np.maximum(1e-12, references[1]))
                if difference > 1e-4: raise RuntimeError(f"Reference not converged: {difference:g}")
                record(dict(case=f.name, conductance_scale=conductance_scale,reference_method=reference_method,reference_relative_difference=difference,
                            reference_wall_s=time.monotonic()-before, reference_calls=f.calls))
                np.savez(out / (f.name + "-reference.npz"), time=times, state=references[1], initial=f.initial)
            except Exception as e:
                record(dict(case=f.name, reference_failed=str(e), wall_s=time.monotonic()-before))
                continue
            for method in methods or ("frozen", "midpoint2", "midpoint4", "implicit", "radau1", "radau2", "radau3", "radau5", "radau7"):
                for k, dt in enumerate(times):
                    f.calls = 0
                    try:
                        diagnostic={};started=time.monotonic()
                        if method.startswith("graded"):
                            candidate=collocation(f,f.initial,dt,int(method[6:]),diagnostic,time_power=2)
                        elif method.startswith("radau"):
                            candidate=collocation(f,f.initial,dt,int(method[5:]),diagnostic)
                        elif method=="implicit":candidate=backward(f,f.initial,dt)
                        else:candidate=exponential(f,f.initial,dt,{"frozen":1,"midpoint2":2,"midpoint4":4}[method])
                        tc, pc = f.observables(candidate); tr, pr = f.observables(references[1][:,k])
                        mass_balance=abs(sum(candidate[:4])-sum(f.initial[:4]))/sum(f.initial[:4])
                        heat_balance=abs(sum(candidate[4:])-sum(f.initial[4:]))/sum(f.initial[4:])
                        record(dict(case=f.name, conductance_scale=conductance_scale,method=method, dt_s=float(dt),
                            max_temperature_relative_error=float(max(abs(tc-tr)/tr)),
                            max_pressure_relative_error=float(max(abs(pc-pr)/pr)),
                            mass_balance=mass_balance, heat_balance=heat_balance,
                            temperature_k=tc.tolist(), reference_k=tr.tolist(), reference_pressure=pr.tolist(),
                            initial=f.initial.tolist(),candidate=candidate.tolist(),
                            solid_capacity=f.cs.tolist(),volumes=f.v.tolist(),
                            wall_s=time.monotonic()-started,**diagnostic))
                    except Exception as e:
                        record(dict(case=f.name, method=method, dt_s=float(dt), failed=str(e)))
        record(dict(production_enabled=False,
                    scope="Infinitesimal-parcel nonlinear conditional mean; MC variance and full model not qualified"))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case")
    p.add_argument("--conductance-scale",type=float,default=1.)
    p.add_argument("--reference",choices=("radau","dae"),default="radau")
    p.add_argument("--methods",nargs="+",choices=("frozen","midpoint2","midpoint4","implicit","radau1","radau2","radau3","radau5","radau7","radau9","radau13","graded3","graded5","graded7","graded9"))
    a=p.parse_args()
    if not np.isfinite(a.conductance_scale) or a.conductance_scale<=0:
        p.error("--conductance-scale must be finite and positive")
    run(a.output,a.case,a.conductance_scale,a.reference,a.methods)
