"""Sequential cross-model finite-stock calibration with whole-cell exclusions.

Identification is scoped to available exposure, never an automatic replacement
of a material's native coefficients or of previously validated components.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from . import protocol_stock as law
from .protocol_stock_data import load
from .thermal_maturation import Simulator
from .sources import save, digest

MODELS = ['lg-inr18650hg2', 'samsung-inr21700-30t', 'kokam-slpb533459h4', 'a123-anr26650m1-b']


def scores(c, prediction):
    error = prediction - c['capacity']
    return dict(rmse_ah=float(np.sqrt(np.mean(error[1:] ** 2))),
                max_abs_ah=float(max(abs(error))),
                rmse_fraction=float(np.sqrt(np.mean(error[1:] ** 2)) / c['capacity'][0]),
                split=c['split'], observations=len(error))


def curve(simulator, candidate, c, dense=False):
    retention, _ = law.trajectory(simulator, candidate['parameters'], c, candidate['reversible'])
    predicted = retention * c['capacity'][0]
    row = dict(id=c['id'], split=c['split'], days=c['clock'].tolist(), cycle_count=c['clock'].tolist(),
               measured_capacity_ah=c['capacity'].tolist(), predicted_capacity_ah=predicted.tolist(),
               **{k:v for k,v in scores(c, predicted).items() if k != 'split'})
    if dense:
        t = np.unique(np.r_[c['time'], np.linspace(0, c['time'][-1], 350)])
        detail = dict(c, time=t, dose=np.interp(t, c['time'], c['dose']))
        q, _ = law.trajectory(simulator, candidate['parameters'], detail, candidate['reversible'])
        row.update(conditional_markers=True, trend_days=np.interp(t,c['time'],c['clock']).tolist(),
                   trend_capacity_ah=(q*c['capacity'][0]).tolist(), trend_label='Integrated finite-stock law',
                   trend_scope='Smooth integration with interval-mean exposure; not a spline through observations')
    return row


def select_for_case(c, groups, training):
    if c['group'] in groups:
        return groups[c['group']], ('fit cell' if c['split']=='fit' else
                                    'same programmed regime; physical cell excluded from fit')
    # Input-only interpolation. Never infer a group from observed aging shape.
    donors = [(key, next(r for r in training if r['group']==key)) for key in groups
              if any(r['group']==key for r in training)]
    donors = [(key,r) for key,r in donors if r['family']==c['family']]
    if not donors:
        raise ValueError('No same-family donor for held condition')
    distance = np.array([np.linalg.norm(np.array(r['features'])-c['features']) for _,r in donors])
    selected = np.argsort(distance)[:3]
    weights = 1 / np.maximum(distance[selected], 1e-8)**2
    weights /= weights.sum()
    # An irreversible donor is represented exactly by f=1. If any donor is
    # reversible, interpolate rates, not arbitrary output-capacity offsets.
    rev = any(groups[donors[i][0]]['reversible'] for i in selected)
    vectors = []
    for i in selected:
        g = groups[donors[i][0]]; p = g['parameters']
        vectors.append(p if g['reversible'] or not rev else p + [30., 0.])
    p = np.asarray(weights) @ np.asarray(vectors)
    return dict(parameters=p.tolist(), reversible=rev), 'input-only three-nearest-regime interpolation; not fitted'


def run_model(model, output, simulator, publish):
    output.mkdir(parents=True, exist_ok=False)
    cases, prior, evidence, scope, allow_recovery = load(model)
    train = [c for c in cases if c['split']=='fit']
    keys = list(dict.fromkeys(c['group'] for c in train))
    save(output/'plan.json', dict(model_id=model, evidence=evidence, scope=scope,
        selection='Every third fit reference withheld; whole other cells and conditions excluded',
        initialization='Distill retained same-model predictions only on fit-cell references, then refit observations',
        recovery='Only timestamped interval-mean HG2 screen; sparse protocol counts use irreversible limit',
        fresh_cycle_limit='HG2 cycling initial loss <=0.1% per nominal charge',
        tolerance_ah=.1, final_reserves_opened=False, native_installed=False))
    state = dict(kind='calendar_capacity' if allow_recovery else 'cycle_aging', model=model,
                 run=output.name, status='running', stage='Finite-stock law: retained seeds, whole-cell exclusions',
                 holdout='Whole other cells/conditions excluded; existing final reserves stay sealed', cases=[],
                 x_axis_label='Original publisher protocol repetitions', assessment=scope)
    def update():
        save(output/'status.json', state); publish(state)
    update()
    groups = {}; selection = {}; displayed = {}
    for number,key in enumerate(keys, 1):
        subset = [c for c in train if c['group']==key]
        limit = 1. if allow_recovery and subset[0]['family']!='1' else 20.
        targets = {c['id']:c['baseline']/c['capacity'][0] for c in subset}
        initial = [np.log(.1), np.log(1.), np.log(.03), 2.]
        distilled = law.fit(simulator, subset, initial, targets=targets, fresh_limit=limit, max_nfev=100)
        save(output/f'seed-{number:03d}.json', distilled)
        def progress(p, calls, objective):
            candidate = dict(parameters=list(p), reversible=len(p)==6)
            for c in subset:
                displayed[c['id']] = curve(simulator, candidate, c)
            state.update(cases=list(displayed.values()), stage=f'{number}/{len(keys)} regimes; {key}',
                         evaluations=calls, assessment=f'Fit objective {objective:.6g}; whole-cell checks excluded')
            update()
        irreversible = law.fit(simulator, subset, distilled['parameters'], subset='selection',
                               fresh_limit=limit, max_nfev=160, callback=progress)
        # Distillation can converge to the saturated branch even though a
        # steep but finite knee fits far better. Retry only failed fits from
        # a physical broad-knee seed; select using fit data, never held cells.
        if irreversible['objective'] > .01:
            alternate = law.fit(simulator, subset, [-1., 6., -4., 2.], subset='selection',
                                fresh_limit=limit, max_nfev=160, callback=progress)
            if alternate['objective'] < irreversible['objective']:
                irreversible = alternate
        candidates = [irreversible]
        selection[key] = [dict(family='irreversible', missing_rmse_fraction=law.missing_score(simulator,irreversible,subset))]
        if allow_recovery:
            reversible = law.fit(simulator, subset, irreversible['parameters']+[0.,np.log(30.)],
                                 reversible=True, subset='selection', fresh_limit=limit,
                                 max_nfev=160, callback=progress)
            candidates.append(reversible)
            selection[key].append(dict(family='slow-recovery', missing_rmse_fraction=law.missing_score(simulator,reversible,subset)))
        # Extra recovery parameters must improve missing-point prediction by 5%.
        chosen = 1 if len(candidates)>1 and selection[key][1]['missing_rmse_fraction'] < .95*selection[key][0]['missing_rmse_fraction'] else 0
        seed = candidates[chosen]
        fitted = law.fit(simulator, subset, seed['parameters'], reversible=seed['reversible'],
                         fresh_limit=limit, max_nfev=220, callback=progress)
        if fitted['objective'] > .01:
            alternative = law.fit(simulator, subset, [-1.,6.,-4.,2.],
                                  fresh_limit=limit, max_nfev=220, callback=progress)
            if alternative['objective'] < fitted['objective']:
                selection[key].append(dict(family='irreversible-full-fit-retry',
                    note='Numerical local-minimum retry after selection; not an independent selection score',
                    previous_full_objective=fitted['objective'], new_full_objective=alternative['objective']))
                fitted=alternative
        groups[key] = fitted
        for c in subset:
            displayed[c['id']] = curve(simulator, fitted, c, dense=True)
        save(output/'partial-parameters.json',groups); save(output/'selection.json',selection)
        state.update(cases=list(displayed.values()), stage=f'{number}/{len(keys)} regimes fitted');update()
        print(model,number,len(keys),key,'objective',fitted['objective'],flush=True)
    # Distill the retained same-model law for unseen conditions. Only its
    # predictions under the declared input are used; no measured target from
    # the held condition enters this calculation. Averaging nonlinear model
    # parameters across regimes is not a valid interpolation of trajectories.
    if allow_recovery:
        for key in dict.fromkeys(c['group'] for c in cases if c['group'] not in groups):
            group = [c for c in cases if c['group']==key]
            limit = 1. if group[0]['family']!='1' else 20.
            target = {c['id']: c['baseline']/c['capacity'][0] for c in group}
            donor, _ = select_for_case(group[0],groups,train)
            seed = donor['parameters'][:4]
            candidate = law.fit(simulator,group,seed,targets=target,fresh_limit=limit,max_nfev=160)
            if candidate['objective'] > .01:
                alternative=law.fit(simulator,group,[-1.,6.,-4.,2.],targets=target,fresh_limit=limit,max_nfev=160)
                if alternative['objective'] < candidate['objective']: candidate=alternative
            candidate['assignment']='Distilled retained same-model prediction using inputs only; no held target used'
            groups[key]=candidate
            save(output/'partial-parameters.json',groups)
        state.update(stage='Checking previously withheld input regimes');update()
    report = {}; numerics = {}; curves = []
    for c in cases:
        fitted, assignment = select_for_case(c,groups,train)
        v,_ = law.trajectory(simulator,fitted['parameters'],c,fitted['reversible'])
        row = scores(c,v*c['capacity'][0]);row.update(assignment=fitted.get('assignment',assignment), baseline=scores(c,c['baseline']))
        report[c['id']] = row
        numerics[c['id']] = law.qualify(simulator,fitted,c)
        curves.append(curve(simulator,fitted,c,dense=True))
    aggregate = {}
    for split in sorted({c['split'] for c in cases}):
        rows = [r for r in report.values() if r['split']==split]
        aggregate[split] = dict(cells=len(rows), rmse_ah=float(np.sqrt(np.mean([r['rmse_ah']**2 for r in rows]))),
            baseline_rmse_ah=float(np.sqrt(np.mean([r['baseline']['rmse_ah']**2 for r in rows]))),
            cells_over_01ah=sum(r['rmse_ah']>.1 for r in rows),max_abs_ah=max(r['max_abs_ah'] for r in rows))
    qualified = all(r['passed'] for r in numerics.values())
    save(output/'report.json',dict(model_id=model,cases=report,aggregate=aggregate,numerical_checks_passed=qualified,
        acceptance='0.1 Ah is RMS goal, not maximum error; no new independent validation claimed'))
    save(output/'numerics.json',numerics)
    profile = dict(format_version=1,model_id=model,qualification='candidate',native_installed=False,
        equation='A=1-P-L; G=(a/(P+L+d0)+b*(P+L)^power)*dose_rate*A; Pdot=f*L/tau; Ldot=G-(f+(1-f)*(1-P)^2)*L/tau',
        capacity_observation='Q/Qinitial=A; no recovered charge or heat; own-voltage cutoff not identified here',
        parameter_layout=['log(a/d0)','log(b)','log(d0)','power','optional logit(f)','optional log(tau_days)'],
        regime_coefficients=groups,scope=scope,numerical_checks_passed=qualified,
        recovery_identifiability='Conditional slow effective recovery only; no within-cycle transient identification',
        input_regimes={key:dict(features=next(c['features'] for c in cases if c['group']==key),
                               family=next(c['family'] for c in cases if c['group']==key),
                               dose_unit=next(c['dose_unit'] for c in cases if c['group']==key)) for key in groups},
        source_evidence=evidence,report=str(output/'report.json'),previous_components_preserved=True,
        limitations=['Effective protocol coefficients are not universal material constants',
                    'Initial measured usable capacity does not identify intrinsic electrode capacity',
                    'No new final reserves opened; development checks have been inspected previously'])
    save(output/'frozen-candidate.json',profile)
    state.update(status='capacity screen complete; candidate only',stage='Frozen whole-cell checks and numerical refinement',
                 cases=curves,assessment=json.dumps(aggregate));update()
    return dict(model_id=model,output=str(output),aggregate=aggregate,numerical_checks_passed=qualified)


def run(output, monitor, models):
    output.mkdir(parents=True,exist_ok=False)
    for name in ('protocol_stock.py','protocol_stock_data.py','protocol_stock_campaign.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    simulator = Simulator(output/'kernel', age_structured=False)
    summary = [];started=time.monotonic()
    def publish(state):
        state=dict(state,wall_seconds=time.monotonic()-started)
        save(output/'status.json',state)
    if monitor:
        monitor.parent.mkdir(parents=True,exist_ok=True)
        pending=monitor.with_suffix('.next')
        pending.symlink_to((output/'status.json').resolve());pending.replace(monitor)
    for model in models:
        summary.append(run_model(model,output/model,simulator,publish))
        save(output/'summary.json',summary)
    save(output/'completion.json',dict(status='finite-stock screens complete',models=len(summary),
        all_numerics_passed=all(r['numerical_checks_passed'] for r in summary),wall_s=time.monotonic()-started))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path);parser.add_argument('--monitor',type=Path)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    args=parser.parse_args();run(args.output,args.monitor,args.models)
