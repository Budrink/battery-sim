"""Numerical admissibility of a fixed physical candidate on two forcing grids.

Uses model-to-model differences only, never experimental capacity residuals.
"""
import numpy as np

class NumericalQualificationError(ValueError):
    def __init__(self, report):
        self.report=report
        super().__init__('Candidate failed forcing-grid qualification')


def check(sim, observer, profile, cases, fine_cases, p, *, capacity_grid_limit_ah=.1):
    checks=[]
    for cell,fine in fine_cases.items():
        if cases[cell]['observations'] != fine['observations']:
            raise ValueError('Forcing-grid observation identity changed')
        capacities=[];events=[];minimum=1.;closure=0.;monotone=True
        for case,tolerance in [(cases[cell],1e-10),(fine,1e-10),(fine,2e-11)]:
            state=sim.history(p,case,profile,tolerance=tolerance)
            if any(not np.isfinite(v).all() for v in state.values()):
                raise ValueError('Nonfinite numerical-check state')
            minimum=min(minimum,*(float(state[k].min()) for k in ('persistent','labile','available')))
            closure=max(closure,float(np.max(abs(state['persistent']+state['labile']+state['available']-1))))
            monotone=monotone and bool(np.all(np.diff(state['persistent'])>=0))
            rows=case['observations']['rows']
            positions=np.searchsorted(case['edges'],[case['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in rows])
            coordinates=observer.coordinates(p,case,state,positions)
            results=[observer.cutoff(case,i,coordinates[i]) for i in range(len(rows))]
            capacities.append(np.array([r['capacity_ah'] for r in results]))
            events.append([r['event'] for r in results])
        if not np.isfinite(capacities).all():
            raise ValueError('Nonfinite numerical-check capacity')
        check=dict(cell=cell,grid_max_ah=float(max(abs(capacities[0]-capacities[1]))),
            tolerance_max_ah=float(max(abs(capacities[1]-capacities[2]))),events_equal=events[0]==events[1]==events[2],
            minimum_stock=minimum,stock_residual=closure,persistent_monotone=monotone)
        checks.append(check)
    grid_limit=capacity_grid_limit_ah
    if not np.isfinite(grid_limit) or grid_limit<=0:raise ValueError('Invalid declared grid tolerance')
    if any(r['grid_max_ah']>grid_limit or r['tolerance_max_ah']>=1e-6 or not r['events_equal']
           or r['minimum_stock'] < -1e-12 or r['stock_residual']>=1e-12 or not r['persistent_monotone'] for r in checks):
        raise NumericalQualificationError(checks)
    return checks
