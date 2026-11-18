"""Research-only sparse moment operators; not a replacement for stochastic MC.

No endpoint/source matrices. Inventories and directed face integrals only.
Patankar corrections follow Offner/Torlo, arXiv:1905.09237, eq.25: negative
quadrature weights reverse the algebraic production/destruction contribution.
Linear solves are algebraic, NOT extra physical Kawasaki visits.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, eye, bmat, vstack, csr_matrix, diags
from scipy.sparse.linalg import spsolve
from probe_gas_large_step import radau_tableau


@dataclass
class GasGraph:
    volumes: np.ndarray
    capacity: np.ndarray
    edges: np.ndarray
    conductance: np.ndarray
    cv_r: float = 1000. / 287.

    @property
    def n(self):
        return len(self.volumes)

    def fluxes(self, state):
        """Shape (field, edge, direction); same infinitesimal MC law as oracle."""
        m, energy = np.asarray(state).reshape(2, self.n)
        if min(m.min(), energy.min()) <= 0 or not np.isfinite(state).all():
            raise ValueError("Invalid physical state")
        a, b = self.edges.T
        t = energy / (m + self.capacity)
        p = m*t/self.volumes
        gamma = 1. + 1./self.cv_r
        sonic = gamma*(2./(gamma+1.))**((gamma+1.)/(gamma-1.))
        critical = (2./(gamma+1.))**(gamma/(gamma-1.))
        hi, lo = np.where(p[a] >= p[b], a, b), np.where(p[a] >= p[b], b, a)
        ratio = p[lo]/p[hi]
        lr = np.log(ratio)
        f2 = np.where(ratio <= critical, sonic,
                      2.*gamma/(gamma-1.)*np.exp(2./gamma*lr)*(-np.expm1((gamma-1.)/gamma*lr)))
        q = self.conductance*np.where(p[a] >= p[b], 1., -1.)*p[hi]*np.sqrt(f2/t[hi])
        entropy = self.cv_r*np.log(t[b]/t[a])+np.log(self.volumes[b]*m[a]/(m[b]*self.volumes[a]))
        sab = np.minimum(0., entropy+(self.cv_r+1.)*(t[a]/t[b]-1.))
        sba = np.minimum(0., -entropy+(self.cv_r+1.)*(t[b]/t[a]-1.))
        exchange = self.conductance*np.sqrt(m[a]*m[b]/(self.volumes[a]*self.volumes[b])*
                     sonic*np.sqrt(t[a]*t[b])*np.exp(sab+sba))
        large = .5*np.hypot(q, 2.*exchange)+.5*abs(q)
        small = np.divide(exchange*exchange, large, out=np.zeros_like(large), where=large>0)
        forward, reverse = np.where(q>=0, large, small), np.where(q>=0, small, large)
        mass = np.stack((forward, reverse), axis=-1)
        heat = gamma*mass*np.stack((t[a], t[b]), axis=-1)
        return np.stack((mass, heat))

    def observables(self, state):
        m, e = np.asarray(state).reshape(2, self.n)
        t = e/(m+self.capacity)
        return 300.*t, m*t/self.volumes

    def stage(self, z, jacobian=False):
        """Local incidence equations with face flux as an algebraic unknown.

        q*abs(q)=orifice_squared(P) avoids differentiating sqrt(abs(dP)).
        Derivatives have only five columns per edge, independent of graph size.
        """
        n=self.n; width=2*n+len(self.edges)
        y=np.exp(z[:2*n]);m,e=y[:n],y[n:]
        t=e/(m+self.capacity);p=m*t/self.volumes
        gamma=1.+1./self.cv_r
        sonic=gamma*(2./(gamma+1.))**((gamma+1.)/(gamma-1.))
        critical=(2./(gamma+1.))**(gamma/(gamma-1.))
        rhs=np.zeros(2*n);constraints=np.zeros(len(self.edges));faces=[]
        rows=[];cols=[];data=[];crow=[];ccol=[];cdata=[]
        for edge,(i,j) in enumerate(self.edges):
            k=self.conductance[edge];q=k*z[2*n+edge]
            lm=np.array([[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.]])
            lt=np.array([[-m[i]/(m[i]+self.capacity[i]),0.,1.,0.,0.],
                         [0.,-m[j]/(m[j]+self.capacity[j]),0.,1.,0.]])
            lp=lm+lt;dq=np.array([0.,0.,0.,0.,k]);ds=[];dds=[]
            for u,v,a,b in ((i,j,0,1),(j,i,1,0)):
                entropy=self.cv_r*np.log(t[v]/t[u])+np.log(self.volumes[v]*m[u]/(m[v]*self.volumes[u]))
                entropy+=(self.cv_r+1.)*(t[u]/t[v]-1.)
                ds.append(min(0.,entropy))
                dds.append(((self.cv_r+1.)*t[u]/t[v]-self.cv_r)*(lt[a]-lt[b])+lm[a]-lm[b]
                           if entropy<0. else np.zeros(5))
            exchange=k*np.sqrt(m[i]*m[j]/(self.volumes[i]*self.volumes[j])*sonic*
                               np.sqrt(t[i]*t[j])*np.exp(ds[0]+ds[1]))
            le=.5*(lm[0]+lm[1]+.5*(lt[0]+lt[1])+dds[0]+dds[1])
            hyp=np.hypot(q,2.*exchange);large=.5*(hyp+abs(q));small=exchange*(exchange/large)
            dl=.5*(q/hyp+(1. if q>=0. else -1.))*dq+2.*exchange*exchange/hyp*le
            dsmall=small*(2.*le-dl/large)
            ab,ba,dab,dba=(large,small,dl,dsmall) if q>=0. else (small,large,dsmall,dl)
            heat=gamma*(t[i]*ab-t[j]*ba)
            dh=gamma*(t[i]*(dab+ab*lt[0])-t[j]*(dba+ba*lt[1]))
            rhs[i]-=q;rhs[j]+=q;rhs[n+i]-=heat;rhs[n+j]+=heat
            faces.append((q,heat))
            hi,lo,a,b=(i,j,0,1) if p[i]>=p[j] else (j,i,1,0)
            ratio=p[lo]/p[hi]
            if ratio<=critical:f2,df2=sonic,0.
            else:
                r1=ratio**(2./gamma);r2=ratio**((gamma+1.)/gamma)
                factor=2.*gamma/(gamma-1.)
                f2=factor*(r1-r2);df2=factor*(2./gamma*r1-(gamma+1.)/gamma*r2)
            sign=1. if hi==i else -1.
            constraints[edge]=z[2*n+edge]*abs(z[2*n+edge])-sign*p[hi]**2*f2/t[hi]
            if jacobian:
                columns=[i,j,n+i,n+j,2*n+edge]
                for row,derivative in ((i,-dq),(j,dq),(n+i,-dh),(n+j,dh)):
                    rows.extend([row]*5);cols.extend(columns);data.extend(derivative)
                dc=-sign*p[hi]**2/t[hi]*(f2*(2.*lp[a]-lt[a])+df2*(lp[b]-lp[a]))
                dc[-1]+=2.*abs(z[2*n+edge])
                crow.extend([edge]*5);ccol.extend(columns);cdata.extend(dc)
        if not jacobian:return rhs,constraints,np.array(faces).T
        jr=coo_matrix((data,(rows,cols)),shape=(2*n,width)).tocsr();jr.eliminate_zeros()
        jc=coo_matrix((cdata,(crow,ccol)),shape=(len(self.edges),width)).tocsr();jc.eliminate_zeros()
        return jr,jc


def divergence(edges, face, n):
    out = np.zeros(n)
    np.add.at(out, edges[:, 0], -face)
    np.add.at(out, edges[:, 1], face)
    return out


class IntervalJacobian:
    """Cached local derivatives; no space-time matrix needed for products.

    Work/storage are O(s*E + s*s*N) / O(s*(N+E)). The small s-by-s
    tableau couples stages, while all spatial work remains edge-local.
    assemble() is only the CPU oracle used to test this operator.
    """

    def __init__(self, graph, states, tableau, dt, scale, pressure_scale):
        self.n = graph.n
        self.stages, self.width = states.shape
        self.local = [graph.stage(state, True) for state in states]
        self.tableau = tableau
        self.dt = dt
        self.scale = scale
        self.pressure_scale = pressure_scale
        self.inventory_diagonal = np.exp(states[:, :2*self.n]) / scale

    def matvec(self, vector):
        delta = np.asarray(vector).reshape(self.stages, self.width)
        rhs = np.array([jr @ row for (jr, _), row in zip(self.local, delta)])
        constraint = np.array([jc @ row for (_, jc), row in zip(self.local, delta)])
        inventory = self.inventory_diagonal * delta[:, :2*self.n]
        inventory -= self.dt * (self.tableau @ rhs) / self.scale
        return np.c_[inventory, constraint / self.pressure_scale].ravel()

    def rmatvec(self, vector):
        weights = np.asarray(vector).reshape(self.stages, self.width)
        inventory = weights[:, :2*self.n]
        rhs_weights = -self.dt * (self.tableau.T @ (inventory / self.scale))
        result = np.array([
            jr.T @ rw + jc.T @ (row[2*self.n:] / self.pressure_scale)
            for (jr, jc), rw, row in zip(self.local, rhs_weights, weights)
        ])
        result[:, :2*self.n] += self.inventory_diagonal * inventory
        return result.ravel()

    @property
    def storage_bytes(self):
        arrays = [self.tableau, self.scale, self.inventory_diagonal]
        arrays += [part for pair in self.local for matrix in pair
                   for part in (matrix.data, matrix.indices, matrix.indptr)]
        return sum(array.nbytes for array in arrays)

    def assemble(self):
        ne = self.width - 2*self.n
        blocks = []
        for i in range(self.stages):
            row = []
            for j, (jr, jc) in enumerate(self.local):
                top = diags(-self.dt*self.tableau[i, j]/self.scale) @ jr
                if i == j:
                    indices = np.arange(2*self.n)
                    top += coo_matrix((self.inventory_diagonal[i], (indices, indices)),
                                      shape=(2*self.n, self.width))
                bottom = jc/self.pressure_scale if i == j else csr_matrix((ne, self.width))
                row.append(vstack((top, bottom)))
            blocks.append(row)
        matrix = bmat(blocks, format='csc')
        matrix.eliminate_zeros()
        return matrix


def positive_solve(initial, denominator, integrated_flux, edges):
    """(I-B)x=initial. B has zero column sum, positive off-diagonals.

    Storage is O(N+E), not O(N*N). No clipping or normalization of inventory.
    Returned face ledger reconstructs every local inventory change.
    """
    n = len(initial)
    if denominator.min() <= 0 or integrated_flux.min(initial=0.) < 0:
        raise ValueError("Invalid positive solve")
    a, b = edges.T
    src, dst = np.r_[a, b], np.r_[b, a]
    amounts = np.r_[integrated_flux[:, 0], integrated_flux[:, 1]]
    rates = amounts/denominator[src]
    matrix = eye(n, format='csc') + coo_matrix((np.r_[rates, -rates],
                      (np.r_[src, dst], np.r_[src, src])), shape=(n,n)).tocsc()
    value = spsolve(matrix, initial)
    error = np.max(abs(matrix@value-initial))/max(abs(initial))
    if not np.isfinite(value).all() or value.min() <= 0 or error > 1e-8:
        raise RuntimeError(f"Positive solve failed: residual={error:g}")
    actual = integrated_flux*np.stack((value[a]/denominator[a], value[b]/denominator[b]), axis=-1)
    signed = actual[:,0]-actual[:,1]
    continuity = max(abs(value-initial-divergence(edges, signed, n)))/sum(initial)
    if continuity > 1e-9:
        raise RuntimeError(f"Face continuity residual {continuity:g}")
    return value, signed, matrix.nnz, error


def patankar_interval(graph, initial, dt, stages=7, corrections=16, power=2):
    """One graded interval; corrections never change the physical time grid."""
    c, base = radau_tableau(stages)
    tableau = base*(power*c**(power-1))[None,:]
    initial = np.asarray(initial).reshape(2, graph.n)
    values = np.repeat(initial[None,:,:], stages, axis=0)
    face = None; max_nnz = 0; residual = 0.
    for _ in range(corrections):
        flux = np.array([graph.fluxes(v) for v in values])
        updated = np.empty_like(values)
        for stage, weights in enumerate(tableau):
            # Reverse directed algebraic contributions for negative weights.
            integrated = dt*(np.einsum('r,rfei->fei', np.maximum(weights,0.), flux)+
                             np.einsum('r,rfei->fei', np.maximum(-weights,0.), flux[...,::-1]))
            stage_face=[]
            for field in range(2):
                value, current, nnz, res = positive_solve(initial[field], values[stage,field],
                                                       integrated[field], graph.edges)
                updated[stage,field]=value;stage_face.append(current)
                max_nnz=max(max_nnz,nnz);residual=max(residual,res)
            if stage==stages-1: face=np.array(stage_face)
        values=updated
    physical_flux=np.array([graph.fluxes(v) for v in values])
    rhs=np.array([[divergence(graph.edges, f[:,0]-f[:,1], graph.n) for f in row]
                  for row in physical_flux])
    # Distinguish a positive/conservative result from a converged interval.
    collocation_residual=float(np.max(abs(values-initial-dt*np.einsum('ij,jfn->ifn',tableau,rhs)) /
                                          initial.sum(axis=1)[None,:,None]))
    final=values[-1]
    balance=float(max(abs(final.sum(axis=1)-initial.sum(axis=1))/initial.sum(axis=1)))
    continuity=max(float(max(abs(final[f]-initial[f]-divergence(graph.edges,face[f],graph.n))) /
                         initial[f].sum()) for f in range(2))
    return final.ravel(), dict(balance=balance,continuity=continuity,
        collocation_residual=collocation_residual,linear_residual=residual,
        max_matrix_nnz=max_nnz,linear_solves=2*stages*corrections,
        face_integrals=face.tolist(),storage_scaling='O(stages*(nodes+edges))',
        stochastic_path_variance_qualified=False)


def sparse_radau_interval(graph, initial, dt, stages=7, power=2, max_iterations=80):
    """Direct inventory/current collocation; no transition/bridge table.

    Sparse LU is a CPU research oracle for the algebraic strategy, not a GPU
    speed claim. Space-time Jacobian has O(stages**2 * edges) entries. Its
    matrix-free application only needs local edge derivatives and O(stages*N)
    vectors. No random-path variance or nonlinear Sik feedback qualification.
    """
    import warnings
    from scipy.sparse.linalg import MatrixRankWarning
    from scipy.optimize import least_squares
    n=graph.n;ne=len(graph.edges);width=2*n+ne
    c,a0=radau_tableau(stages);a=a0*(power*c**(power-1))[None,:]
    initial=np.asarray(initial).ravel()
    scale=np.repeat(initial.reshape(2,n).sum(axis=1)/n,n)
    pressure_scale=max(graph.observables(initial)[1])**2
    initial_flux=graph.fluxes(initial)
    # Preserve EXACT stationary mass/energy moments without log/exp roundoff
    # seeding an arbitrary circulation in a null cycle. No pressure deadband.
    # Countercrossings still exist: this shortcut is NOT a species/MC sampler.
    if np.count_nonzero(initial_flux[:,:,0]-initial_flux[:,:,1]) == 0:
        return initial.copy(), dict(balance=0.,collocation_residual=0.,max_matrix_nnz=0,
            algebraic_evaluations=0,newton_iterations=0,least_squares_fallback=False,
            regularized_searches=0,face_integrals=np.zeros((2,ne)).tolist(),
            face_constitutive_error=0.,state_reconstruction_error=0.,
            storage_scaling='O(stages*(nodes+edges))',stochastic_path_variance_qualified=False,
            exact_stationary_moments=True)
    start=[]
    for ci in c**power:
        guess=np.concatenate([positive_solve(initial[f*n:(f+1)*n],initial[f*n:(f+1)*n],
                                            dt*ci*initial_flux[f],graph.edges)[0] for f in range(2)])
        physical=graph.fluxes(guess)[0]
        start.append(np.r_[np.log(guess),(physical[:,0]-physical[:,1])/graph.conductance])
    z=np.array(start).ravel();evaluations=0;max_nnz=0

    def evaluate(value):
        nonlocal evaluations
        evaluations+=1
        zs=value.reshape(stages,width)
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            ys=np.exp(zs[:,:2*n]);local=[graph.stage(v) for v in zs]
            rhs=np.array([v[0] for v in local]);constraint=np.array([v[1] for v in local])
            return np.c_[(ys-initial-dt*a@rhs)/scale,constraint/pressure_scale].ravel()

    def jac(value):
        nonlocal max_nnz
        matrix=IntervalJacobian(graph,value.reshape(stages,width),a,dt,scale,pressure_scale).assemble()
        max_nnz=max(max_nnz,matrix.nnz)
        return matrix

    residual=evaluate(z);norm=max(abs(residual));iterations=0;fallback=False;regularized=0
    # Near equal pressure a cycle has a nearly null current direction in the
    # inverse orifice Jacobian. Regularize ONLY Newton's search direction,
    # never the actual channel law/residual or an accepted face current.
    flow_diagonal=np.tile(np.r_[np.zeros(2*n),np.ones(ne)],stages)
    for iterations in range(1,max_iterations+1):
        if norm<1e-9:break
        matrix=jac(z)
        accepted=False
        for damping in (0.,1e-8,1e-6,1e-4,1e-2,1.):
            with warnings.catch_warnings():
                warnings.simplefilter('error',MatrixRankWarning)
                try:direction=spsolve(matrix+diags(damping*flow_diagonal),-residual)
                except (MatrixRankWarning,RuntimeError):continue
            if not np.isfinite(direction).all():continue
            alpha=min(1.,2./max(2.,max(abs(direction.reshape(stages,width)[:,:2*n]).ravel())))
            for _ in range(24):
                trial=z+alpha*direction
                try:r=evaluate(trial);newnorm=max(abs(r))
                except (ValueError,FloatingPointError):newnorm=float('inf')
                if newnorm < norm*(1.-1e-4*alpha):
                    z,residual,norm=trial,r,newnorm;accepted=True;regularized+=damping>0.;break
                alpha*=.5
            if accepted:break
        if not accepted:break
    if norm>1e-8:
        fallback=True
        lower=np.tile(np.r_[np.log(scale*1e-12),np.full(ne,-np.inf)],stages)
        upper=np.tile(np.r_[np.log(scale*n*1.0001),np.full(ne,np.inf)],stages)
        result=least_squares(evaluate,z,jac=jac,bounds=(lower,upper),max_nfev=200,
            xtol=1e-12,ftol=None,gtol=None,tr_solver='lsmr',
            tr_options={'atol':1e-12,'btol':1e-12,'maxiter':1000})
        z=result.x;norm=max(abs(evaluate(z)))
    if not np.isfinite(norm) or norm>1e-8:
        raise RuntimeError(f'Sparse Radau residual={norm:g}; evals={evaluations}')
    zs=z.reshape(stages,width)
    faces=np.array([graph.stage(v)[2] for v in zs])
    face=dt*np.einsum('r,rfe->fe',a[-1],faces)
    # A small squared-orifice residual does NOT imply a small face flow near
    # equal pressure. Cycle currents can cancel in nodal balance completely.
    # Check against the UNSQUARED original physical law, edge by edge.
    physical=np.array([graph.fluxes(np.exp(v[:2*n])) for v in zs])
    physical_signed=physical[:,:,:,0]-physical[:,:,:,1]
    mismatch=dt*np.einsum('r,rfe->fe',abs(a[-1]),abs(faces-physical_signed))
    donor_scale=np.minimum(initial.reshape(2,n)[:,graph.edges[:,0]],
                           initial.reshape(2,n)[:,graph.edges[:,1]])
    face_law_error=float(np.max(mismatch/donor_scale))
    final=np.array([initial[f*n:(f+1)*n]+divergence(graph.edges,face[f],n) for f in range(2)])
    if final.min()<=0:raise RuntimeError('Negative reconstructed inventory')
    balance=max(abs(final.sum(axis=1)-initial.reshape(2,n).sum(axis=1))/initial.reshape(2,n).sum(axis=1))
    return final.ravel(),dict(balance=float(balance),collocation_residual=float(norm),
        max_matrix_nnz=max_nnz,algebraic_evaluations=evaluations,newton_iterations=iterations,
        least_squares_fallback=fallback,regularized_searches=regularized,face_integrals=face.tolist(),
        face_constitutive_error=face_law_error,
        state_reconstruction_error=float(max(abs(final.ravel()-np.exp(zs[-1,:2*n]))/scale)),
        storage_scaling='O(stages**2 * edges); matrix-free O(stages*(nodes+edges))',
        stochastic_path_variance_qualified=False)
