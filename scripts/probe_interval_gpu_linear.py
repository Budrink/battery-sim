"""Diagnostic CUDA linear solve for the interval operator, NOT production.

CPU builds exact local derivatives once; CUDA holds all Krylov vectors. No
endpoint/source matrices. This measures a necessary Newton subproblem, not
the cost or accuracy of a whole nonlinear/chemical step. The real-topology
case has frozen initial open passages and a synthetic hot spot (no shell
opening, LTE inventory, reaction, or momentum memory).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import block_diag

from gas_sparse_interval import GasGraph, IntervalJacobian, positive_solve
from probe_gas_large_step import Fixture, radau_tableau


def csr_cuda(matrix):
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr.astype(np.int64), device='cuda'),
        torch.as_tensor(matrix.indices.astype(np.int64), device='cuda'),
        torch.as_tensor(matrix.data, device='cuda'), size=matrix.shape)


def equilibrate(operator):
    """Exact row norms, then column norms of row-scaled J; sparse edge caches."""
    n = operator.n
    a, dt, scale = operator.tableau, operator.dt, operator.scale
    d = operator.inventory_diagonal
    jr2 = np.array([np.asarray(jr.power(2).sum(axis=1)).ravel() for jr, _ in operator.local])
    jc2 = np.array([np.asarray(jc.power(2).sum(axis=1)).ravel() for _, jc in operator.local])
    jr_diag = np.array([jr[:, :2*n].diagonal() for jr, _ in operator.local])
    row2 = d*d - 2*dt*np.diag(a)[:, None]*d*jr_diag/scale + dt*dt*(a*a)@jr2/scale**2
    row2 = np.c_[row2, jc2 / operator.pressure_scale**2]
    left = 1/np.sqrt(np.maximum(row2, 1e-100))
    col2 = []
    for j, (jr, jc) in enumerate(operator.local):
        weights = dt*dt*(a[:, j]**2 @ left[:, :2*n]**2)/scale**2
        c = np.asarray(jr.power(2).T @ weights).ravel()
        c += np.asarray(jc.power(2).T @ (left[j, 2*n:]**2/operator.pressure_scale**2)).ravel()
        c[:2*n] += left[j, :2*n]**2*(d[j]**2 - 2*dt*a[j,j]*d[j]*jr_diag[j]/scale)
        col2.append(c)
    return left, 1/np.sqrt(np.maximum(col2, 1e-100))


class CudaInterval:
    def __init__(self, operator, left, right):
        self.n, self.s, self.w = operator.n, operator.stages, operator.width
        self.r = csr_cuda(block_diag([jr for jr, _ in operator.local]))
        self.c = csr_cuda(block_diag([jc for _, jc in operator.local]))
        self.rt = self.r.transpose(0, 1).to_sparse_csr()
        self.ct = self.c.transpose(0, 1).to_sparse_csr()
        tensor = lambda x: torch.as_tensor(x, device='cuda', dtype=torch.float64)
        self.a = tensor(operator.tableau)
        self.d = tensor(operator.inventory_diagonal)
        self.scale = tensor(operator.scale)
        self.ps = tensor(operator.pressure_scale)
        self.left, self.right = tensor(left), tensor(right)
        self.dt = operator.dt

    def matvec(self, vector):
        v = vector.reshape(self.s, self.w)*self.right
        rhs = torch.mv(self.r, v.flatten()).reshape(self.s, 2*self.n)
        con = torch.mv(self.c, v.flatten()).reshape(self.s, -1)
        y = torch.cat((self.d*v[:, :2*self.n] - self.dt*(self.a@rhs)/self.scale,
                       con/self.ps), dim=1)
        return (y*self.left).flatten()

    def rmatvec(self, vector):
        v = vector.reshape(self.s, self.w)*self.left
        rhs = -self.dt*(self.a.T@(v[:, :2*self.n]/self.scale))
        y = (torch.mv(self.rt, rhs.flatten()) + torch.mv(self.ct, (v[:, 2*self.n:]/self.ps).flatten()))
        y = y.reshape(self.s, self.w)
        y[:, :2*self.n] += self.d*v[:, :2*self.n]
        return (y*self.right).flatten()


def cgls(operator, b, iterations=256):
    """Normal-equation diagnostic, not claiming adequate preconditioning.

    No CPU vector/scalar read inside an iteration. Residual is checked only
    every 32 iterations. Fixed roundoff guards protect Krylov divisions,
    not any physical flux, pressure, or state.
    """
    x = torch.zeros_like(b)
    r = b.clone()
    s = operator.rmatvec(r)
    p = s.clone()
    gamma = torch.dot(s, s)
    bnorm = torch.linalg.vector_norm(b)
    history = []
    before = time.perf_counter()
    for i in range(iterations):
        q = operator.matvec(p)
        alpha = gamma/torch.clamp(torch.dot(q, q), min=1e-300)
        x += alpha*p
        r -= alpha*q
        s = operator.rmatvec(r)
        next_gamma = torch.dot(s, s)
        beta = next_gamma/torch.clamp(gamma, min=1e-300)
        p = s + beta*p
        gamma = next_gamma
        if (i+1) % 32 == 0:
            norm = float(torch.linalg.vector_norm(operator.matvec(x)-b)/bnorm)
            history.append(dict(iterations=i+1, relative_residual=norm))
            if not np.isfinite(norm) or norm < 1e-7:
                break
    torch.cuda.synchronize()
    return x, history, time.perf_counter()-before


def gmres(operator, b, iterations=256, restart=32):
    """Direct nonsymmetric Krylov comparison; no normal equations."""
    x=torch.zeros_like(b);bnorm=torch.linalg.vector_norm(b)
    history=[];before=time.perf_counter()
    for outer in range(0,iterations,restart):
        r=b-operator.matvec(x);beta=torch.linalg.vector_norm(r)
        basis=torch.zeros((b.numel(),restart+1),device='cuda',dtype=b.dtype)
        h=torch.zeros((restart+1,restart),device='cuda',dtype=b.dtype)
        basis[:,0]=r/torch.clamp(beta,min=1e-300)
        for j in range(restart):
            w=operator.matvec(basis[:,j])
            active=basis[:,:j+1]
            projection=active.T@w;w-=active@projection
            correction=active.T@w;w-=active@correction
            length=torch.linalg.vector_norm(w)
            h[:j+1,j]=projection+correction;h[j+1,j]=length
            basis[:,j+1]=w/torch.clamp(length,min=1e-300)
        target=torch.zeros(restart+1,device='cuda',dtype=b.dtype);target[0]=beta
        y=torch.linalg.lstsq(h,target,driver='gels').solution
        x+=basis[:,:restart]@y
        norm=float(torch.linalg.vector_norm(operator.matvec(x)-b)/bnorm)
        history.append(dict(iterations=outer+restart,relative_residual=norm))
        if not np.isfinite(norm) or norm<1e-7:break
    torch.cuda.synchronize()
    return x,history,time.perf_counter()-before


def make_problem(source, dt):
    if source is None:
        f = Fixture('hot_LTE', [873.15,298.15,298.15,298.15], [1.,1.,1.,1.], capacity=100.)
        f.edges.extend([(3,0),(0,2),(1,3)])
        g = GasGraph(f.v,f.cs,np.array(f.edges),np.full(6,f.k))
        return g, f.initial, 'small_cyclic_LTE'
    j = json.loads(source.read_text())['assembly']['gas_network']
    nodes = j['compartments']; index = {x['id']:i for i,x in enumerate(nodes)}
    edges = [e for e in j['channels'] if e['area_m2']>0 and e.get('opening_pressure_pa',0)==0]
    volume_ref = 1e-7
    mass_ref = 101325*volume_ref/(287*300)
    volumes = np.array([v['volume_m3']/volume_ref for v in nodes])
    mass = np.array([v['initial_mass_kg']/mass_ref for v in nodes])
    temperature = np.array([v['initial_temperature_k']/300 for v in nodes])
    # A diagnostic hot spot, not a saved explosion state or calibrated replay.
    hot = next(i for i,v in enumerate(nodes) if v['id'].startswith('aligned-inner-'))
    temperature[hot] = 1000./300
    mass[hot] *= 2.
    conductance = np.array([e['area_m2']*e.get('discharge_coefficient',.7)/volume_ref*
                           np.sqrt(287*300/e.get('hydraulic_resistance_factor',1.)) for e in edges])
    g = GasGraph(volumes,np.zeros(len(nodes)),np.array([(index[e['from']],index[e['to']]) for e in edges]),conductance)
    return g, np.r_[mass,mass*temperature], 'real_geometry_synthetic_hot_spot_no_LTE'


def run(source, dt, iterations, method='cgls', predictor='constant'):
    global torch
    import torch
    g, initial, kind = make_problem(source,dt)
    n=g.n; s=7; c,a=radau_tableau(s); a=a*(2*c)[None,:]
    flux=g.fluxes(initial)[0]; q=(flux[:,0]-flux[:,1])/g.conductance
    states=np.tile(np.r_[np.log(initial),q],(s,1))
    if predictor=='implicit':
        fluxes=g.fluxes(initial)
        guesses=[]
        for ci in c*c:
            y=np.concatenate([positive_solve(initial[f*n:(f+1)*n],initial[f*n:(f+1)*n],
                               dt*ci*fluxes[f],g.edges)[0] for f in range(2)])
            fq=g.fluxes(y)[0]
            guesses.append(np.r_[np.log(y),(fq[:,0]-fq[:,1])/g.conductance])
        states=np.array(guesses)
    # LOCAL inventories, not a global mean which could hide small-node errors.
    scale=initial.copy(); ps=max(g.observables(initial)[1])**2
    before=time.perf_counter()
    op=IntervalJacobian(g,states,a,dt,scale,ps)
    lhs,rhs=equilibrate(op)
    setup=time.perf_counter()-before
    cu=CudaInterval(op,lhs,rhs)
    local=[g.stage(z) for z in states]
    f=np.array([x[0] for x in local]);con=np.array([x[1] for x in local])
    residual=np.c_[(np.exp(states[:,:2*n])-initial-dt*a@f)/scale,con/ps]
    b=torch.as_tensor((-residual*lhs).ravel(),device='cuda')
    v=np.random.default_rng(42).normal(size=states.size)
    vt=torch.as_tensor(v,device='cuda')
    expected=(op.matvec((v.reshape(states.shape)*rhs).ravel()).reshape(states.shape)*lhs).ravel()
    actual=cu.matvec(vt).cpu().numpy()
    error=float(np.max(abs(actual-expected))/max(abs(expected)))
    expected_t=(op.rmatvec((v.reshape(states.shape)*lhs).ravel()).reshape(states.shape)*rhs).ravel()
    actual_t=cu.rmatvec(vt).cpu().numpy()
    error_t=float(np.max(abs(actual_t-expected_t))/max(abs(expected_t)))
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    cu.matvec(vt);torch.cuda.synchronize();start.record()
    for _ in range(100):cu.matvec(vt)
    end.record();end.synchronize();product_ms=start.elapsed_time(end)/100
    x,history,wall=(gmres if method=='gmres' else cgls)(cu,b,iterations)
    delta=(x.reshape(states.shape)*cu.right).cpu().numpy().ravel()
    unscaled=op.matvec(delta)+residual.ravel()
    row=dict(kind=kind,source=str(source),nodes=n,edges=len(g.edges),dt_s=dt,method=method,predictor=predictor,
             cuda_device=torch.cuda.get_device_name(),coefficient_setup_cpu_s=setup,
             cuda_product_relative_error=error,cuda_adjoint_relative_error=error_t,
             cuda_product_ms=product_ms,cuda_linear_solve_wall_s=wall,
             history=history,unscaled_residual_max=float(max(abs(unscaled))),
             unscaled_relative_residual=float(np.linalg.norm(unscaled)/np.linalg.norm(residual)),
             linear_solve_passed=bool(history[-1]['relative_residual']<1e-7 and max(abs(unscaled))<1e-7),
             full_nonlinear_step=False,production_speed_qualified=False,
             sparse_cpu_coefficient_setup=True,host_checks_every_iterations=32)
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path)
    p.add_argument('--dt',type=float,default=.2)
    p.add_argument('--iterations',type=int,default=256)
    p.add_argument('--method',choices=['cgls','gmres'],default='cgls')
    p.add_argument('--predictor',choices=['constant','implicit'],default='constant')
    args=p.parse_args()
    print(json.dumps(run(args.source,args.dt,args.iterations,args.method,args.predictor),indent=2,allow_nan=False))
