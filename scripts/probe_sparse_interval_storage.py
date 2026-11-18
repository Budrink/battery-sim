"""Storage/product probe on real adjacency, NOT a physical stand replay.

Synthetic positive inventories and conductances isolate scaling of the
space-time operator. No full Jacobian or endpoint/source table is built.
The product timing excludes coefficient construction and nonlinear solves.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from gas_sparse_interval import GasGraph, IntervalJacobian
from probe_gas_large_step import radau_tableau


def run(source, repeats):
    contract = json.loads(source.read_text())
    network = contract['assembly']['gas_network']
    compartments = network['compartments']
    indices = {node['id']: i for i, node in enumerate(compartments)}
    edges = np.array([(indices[edge['from']], indices[edge['to']])
                      for edge in network['channels']], dtype=int)
    n, ne = len(compartments), len(edges)
    rng = np.random.default_rng(20261114)
    graph = GasGraph(np.ones(n), np.full(n, .5), edges, np.ones(ne))
    m, energy = rng.uniform(.8, 1.2, (2, n))
    state = np.r_[np.log(m), np.log(energy), rng.uniform(-1., 1., ne)]
    stages = np.tile(state, (7, 1))
    c, a = radau_tableau(7)
    before = time.perf_counter()
    operator = IntervalJacobian(graph, stages, a*(2*c)[None, :], .2, np.ones(2*n), 1.)
    setup_s = time.perf_counter()-before
    v = rng.normal(size=stages.size)
    w = rng.normal(size=stages.size)
    actual, adjoint = operator.matvec(v), operator.rmatvec(w)
    error = abs(w@actual-adjoint@v)/max(1., abs(w@actual))
    samples = []
    for _ in range(repeats):
        before = time.perf_counter()
        operator.matvec(v)
        samples.append(time.perf_counter()-before)
    return dict(source=str(source), nodes=n, edges=ne, stages=7,
                algebraic_unknowns=stages.size, cached_operator_bytes=operator.storage_bytes,
                vector_bytes=v.nbytes, coefficient_setup_s=setup_s,
                cpu_product_median_s=float(np.median(samples)), adjoint_relative_error=float(error),
                full_stand_replay=False, production_speed_qualified=False,
                synthetic_state=True, synthetic_conductance=True,
                dense_endpoint_source_tables=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.repeats), indent=2))
