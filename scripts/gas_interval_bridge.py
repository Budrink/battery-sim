"""Diagnostic Markov bridges for interval currents, including graph cycles.

P[d,s] is an endpoint probability. M[e,d,s] is the probability-weighted
conditional signed crossing count. M/P is a Rao-Blackwellized path current,
NOT a randomly realized microscopic path or its second moment. This keeps
endpoint/face continuity and the first current moment, but removes conditional
circulation noise. Nonlinear momentum feedback still needs qualification.
No physical substeps, forest routing, or probability clipping are used here.
"""
import numpy as np
from scipy.linalg import expm, expm_frechet, lu_factor, lu_solve


def validate_generator(q, edges):
    q = np.asarray(q, dtype=float)
    n = len(q)
    if q.shape != (n, n) or not np.all(np.isfinite(q)):
        raise ValueError("Invalid generator")
    off = q.copy(); np.fill_diagonal(off, 0.)
    if np.min(off) < 0 or np.max(abs(q.sum(axis=0))) > 1e-12*max(1., abs(q).max()):
        raise ValueError("Generator must have positive rates and conservative columns")
    covered = np.zeros_like(q, dtype=bool)
    for a, b in edges:
        if not (0 <= a < n and 0 <= b < n and a != b) or covered[a, b]:
            raise ValueError("Invalid/duplicate edge")
        covered[a, b] = covered[b, a] = True
    if np.any(off[~covered] != 0):
        raise ValueError("Missing face for a nonzero transition rate")
    return q


def validate_bridge(p, positive, negative, edges):
    n = len(p)
    if not all(np.all(np.isfinite(x)) for x in (p, positive, negative)):
        raise ValueError("Nonfinite bridge")
    # Negative path counts invalidate the Markov interpretation even if P is
    # positive. Never silently clip them to rescue a collocation formula.
    if min(p.min(), positive.min(initial=0.), negative.min(initial=0.)) < 0:
        raise ValueError("Negative transition probability or conditional crossing count")
    if np.max(abs(p.sum(axis=0)-1.)) > 1e-10:
        raise ValueError("Nonconservative transition")
    signed = positive-negative
    div = np.zeros((n, n, n))  # node, destination, source
    for e, (a, b) in enumerate(edges):
        div[a] -= signed[e]; div[b] += signed[e]
    expected = np.array([(np.eye(n)[i, :, None]-np.eye(n)[i, None, :])*p for i in range(n)])
    error = float(np.max(abs(div-expected)))
    if error > 1e-9*max(1., abs(signed).max(initial=0.)):
        raise ValueError(f"Conditional face continuity failed: {error:g}")
    # An impossible endpoint must not carry hidden face current.
    if np.any(positive[:, p == 0] != 0) or np.any(negative[:, p == 0] != 0):
        raise ValueError("Nonzero path weight for impossible endpoint")
    return dict(probability=p, positive=positive, negative=negative,
                signed=signed, continuity_error=error)


def exponential_bridge(generator, edges, dt):
    """Exact frozen-generator reference via derivatives of a tilted generator.

    Only the counted OFF-DIAGONAL rate is tilted; changing its diagonal too
    differentiates the escape rate and is not a crossing-count generating law.
    """
    q = validate_generator(generator, edges)
    if not (dt > 0 and np.isfinite(dt)):
        raise ValueError("Invalid physical interval")
    p = expm(dt*q)
    counts = []
    for direction in (1, -1):
        rows = []
        for a, b in edges:
            if direction < 0: a, b = b, a
            tilt = np.zeros_like(q); tilt[b, a] = dt*q[b, a]
            rows.append(expm_frechet(dt*q, tilt, compute_expm=False))
        counts.append(np.array(rows))
    return validate_bridge(p, *counts, edges)


def collocation_bridge(generators, tableau, edges, dt):
    """One interval: reuse one LU factorization for forward and adjoint maps.

    This is a small-network diagnostic, not a dense full-network GPU design.
    Internal collocation responses can be signed, so positive P alone is NOT
    sufficient: validate_bridge also checks directional path-count weights.
    """
    qs = [validate_generator(q, edges) for q in generators]
    stages, n = len(qs), len(qs[0])
    a = np.asarray(tableau)
    if a.shape != (stages, stages) or not (dt > 0):
        raise ValueError("Invalid tableau or interval")
    block = np.eye(stages*n)
    for i in range(stages):
        for j in range(stages):
            block[i*n:(i+1)*n, j*n:(j+1)*n] -= dt*a[i,j]*qs[j]
    factor = lu_factor(block)
    x = lu_solve(factor, np.tile(np.eye(n), (stages, 1))).reshape(stages, n, n)
    terminal = np.zeros((stages*n, n)); terminal[-n:] = np.eye(n)
    adjoint = lu_solve(factor, terminal, trans=1).T.reshape(n, stages, n)
    z = dt*np.einsum('dik,ij->jdk', adjoint, a)
    counts = []
    for direction in (1, -1):
        rows = []
        for u, v in edges:
            if direction < 0: u, v = v, u
            rows.append(sum(q[v,u]*zj[:,v,None]*xj[u,None,:]
                            for q, zj, xj in zip(qs, z, x)))
        counts.append(np.array(rows))
    return validate_bridge(x[-1], *counts, edges)


def sample_bridge(initial, bridge, packets, shifts):
    """Vectorized reference for endpoint + conditional integrated face flux."""
    initial = np.asarray(initial)
    p = bridge['probability']; n = len(p)
    result = np.zeros(n); face = np.zeros(len(bridge['signed']))
    for source in range(n):
        draws = (np.arange(packets)+shifts[source])/packets
        dest = np.searchsorted(np.cumsum(p[:,source]), draws, side='right')
        if np.max(dest) >= n:
            raise ValueError("CDF does not cover sample")
        count = np.bincount(dest, minlength=n)
        amount = initial[source]*count/packets
        result += amount
        selected = count > 0
        face += bridge['signed'][:,selected,source] @ (amount[selected]/p[selected,source])
    return result, face
