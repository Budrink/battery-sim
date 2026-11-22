"""Independent state integration and input refinement for the offline coupling.

Passing these checks establishes numerical consistency, not experimental fit
or a continuous charge/energy ledger while the effective capacity changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .charge_diffusion import cutoff, initial_occupancy
from .maturation import Simulator, reference, interval, coefficients
from .ncr_diffusion_data import load as electrical_data
from .repeat_access_data import load
from .sources import digest, save
from .diffusion_aging_observation import from_frozen


def sampled_reference(p,case,state,sim,power):
    """Deterministic local ODE checks for very long forcing grids.

    This checks selected transitions, not accumulated full-history error.
    Full coarse-history ODE comparisons remain separate evidence.
    """
    c=coefficients(p);dt=np.diff(case['edges']);q=sim.exposure(case,c['beta'])
    indices=np.unique(np.r_[np.linspace(0,len(dt)-1,256,dtype=int),
        np.argsort(q/dt)[-64:],case['positions']-1,case['first_positions']-1])
    error=0.
    for i in indices:
        expected=interval(state['persistent'][i],state['labile'][i],dt[i],q[i]/dt[i],
            c['a'],c['b'],c['d0'],c['fixed_fraction'],c['tau_days'],
            recovery_power=2.,load_per_surviving=True,generation_power=power)
        error=max(error,abs(expected[0]-state['persistent'][i+1]),abs(expected[1]-state['labile'][i+1]))
    return error,len(indices)


def run(fitted, output, inputs=None, fine_inputs=None, reference_mode='full'):
    output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((fitted / 'frozen-candidate.json').read_text())
    plan = json.loads((fitted / 'plan.json').read_text())
    targets = json.loads((Path(plan['electrical_source']) / 'conditional-parameters.json').read_text())
    reports = {r['cell']: r for r in json.loads((fitted / 'report.json').read_text())}
    p = np.array(frozen['parameters'])
    common = frozen['common']
    power = frozen.get('generation_power', 2.)
    sim = Simulator(output / 'kernel', recovery_power=2., load_per_surviving=True, generation_power=power)
    rows = []; curves = []
    folders = [inputs or Path('data/development/ncr-repeat-access-inputs-20261120-r1'),
               fine_inputs or Path('data/development/ncr-repeat-access-inputs-20261120-r2')]
    same_inputs=digest(folders[0]/'manifest.json')==plan['input_manifest_sha256']
    for cell in ('2_117', '2_079', '2_118', '2_081'):
        initial = targets[cell][0]['parameters']
        ratio = np.exp(initial[1]) / frozen['tau_reference_s']
        def coordinates(case, first):
            key = 'first_temperature_c' if first else 'second_temperature_c'
            return 298.15 / np.array([r[key] + 273.15 for r in case['repeat_rows']]) - 1. - frozen['thermal_reference_coordinate']
        def prepare(folder):
            case = load(folder, cell)
            normalized_ratio = ratio
            if frozen.get('thermal_transport'):
                normalized_ratio *= np.exp(-p[13] * coordinates(case, True)[0])
            multiplier = normalized_ratio ** p[12] if frozen.get('initial_transport') else 1.
            # Separate sparse copies: neither cached inputs nor raw data change.
            for key in ('dose', 'positive_m1', 'positive_m2'):
                case[key] = csr_matrix(case[key]) * multiplier
            case['qualification_multiplier'] = multiplier
            return case
        def mapping(state, case, first=False):
            positions=case['first_positions'] if first else case['positions']
            persistent = state['persistent'][positions]
            labile = state['labile'][positions]
            key='first_temperature_c' if first else 'second_temperature_c'
            return from_frozen(frozen,persistent,labile,initial_tau_s=np.exp(initial[1]),initial_r_ohm=np.exp(initial[2]),
                temperature_c=[r[key] for r in case['repeat_rows']],initial_temperature_c=case['repeat_rows'][0]['first_temperature_c'])
        case = prepare(folders[0])
        state = sim(p[:6], case)
        tighter=sim(p[:6],case,subdivisions=2)
        solver_refinement_error=float(max(np.max(abs(state[k]-tighter[k])) for k in ('persistent','labile','available')))
        del tighter
        if reference_mode=='full':
            independent = reference(p[:6], case, recovery_power=2., load_per_surviving=True, generation_power=power)
            reference_error=float(max(np.max(abs(state[k]-independent[k])) for k in ('persistent','labile','available')))
            reference_count=len(case['edges'])-1
        else:
            reference_error,reference_count=sampled_reference(p[:6],case,state,sim,power)
        actual_parameters = mapping(state, case)
        fine = prepare(folders[1])
        refined = sim(p[:6], fine)
        fine_parameters = mapping(refined, fine)
        electrical_rows = electrical_data(cell)
        def capacities(parameters, repeat=1):
            inputs = [r for r in electrical_rows if r['repeat'] == repeat]
            return np.array([cutoff(
                r['current_a'], initial_occupancy(r['initial_v'], common['ocv_parameters']),
                q, common['surface_fraction'], np.exp(lt), np.exp(lr),
                common['fast_r_ohm'], common['ocv_parameters'])['capacity_ah']
                for r, (q, lt, lr) in zip(inputs, parameters)])
        row = dict(cell=cell, exposure_multiplier=float(case['qualification_multiplier']),
            independent_max_state=reference_error,reference_intervals=reference_count,
            solver_refinement_max_state=solver_refinement_error,
            saved_parameter_max_difference=float(np.max(abs(actual_parameters - reports[cell]['parameters']))),
            cutoff_refinement_max_ah=float(max(
                np.max(abs(capacities(actual_parameters)-capacities(fine_parameters))),
                np.max(abs(capacities(mapping(state,case,first=True),0)-capacities(mapping(refined,fine,first=True),0))))),
            persistent_monotone=bool(np.all(np.diff(state['persistent']) >= 0)),
            minimum_stock=float(min(state['labile'].min(), state['available'].min())),
            stock_residual=float(np.max(abs(state['persistent'] + state['labile'] + state['available'] - 1))))
        rows.append(row)
        print(json.dumps(row), flush=True)
        for repeat in (0,1):
            inputs_rows=[r for r in electrical_rows if r['repeat']==repeat]
            predicted=capacities(mapping(state,case,first=repeat==0),repeat)
            refined_prediction=capacities(mapping(refined,fine,first=repeat==0),repeat)
            measured=np.array([r['capacity_ah'] for r in inputs_rows]);error=predicted-measured
            changes=np.diff(measured);significant=abs(changes)>=.03
            curves.append(dict(cell=cell,repeat=repeat,
                days=case['edges'][case['first_positions'] if repeat==0 else case['positions']].tolist(),
                measured_capacity_ah=measured.tolist(),predicted_capacity_ah=predicted.tolist(),
                refined_capacity_ah=refined_prediction.tolist(),
                rmse_ah=float(np.sqrt(np.mean(error**2))),max_abs_ah=float(np.max(abs(error))),
                change_rmse_ah=float(np.sqrt(np.mean(np.diff(error)**2))),
                significant_changes=int(significant.sum()),
                missed_change_directions=int(np.count_nonzero(significant & (changes*np.diff(predicted)<=0)))))
        save(output/'comparison-curves.json',curves)
    save(output / 'report.json', dict(rows=rows,
        reference_mode=reference_mode,same_inputs_as_fit=same_inputs,
        source_sha256=digest(Path(__file__)),
        frozen_sha256=digest(fitted / 'frozen-candidate.json'),
        input_manifests=[dict(path=str(f / 'manifest.json'), sha256=digest(f / 'manifest.json')) for f in folders],
        qualified_offline=all(r['independent_max_state'] < 1e-7
            and r['solver_refinement_max_state'] < 1e-7
            and (not same_inputs or r['saved_parameter_max_difference'] < 1e-7)
            and r['cutoff_refinement_max_ah'] < .001
            and r['persistent_monotone'] and r['minimum_stock'] >= 0
            and r['stock_residual'] < 1e-12 for r in rows),
        native_cuda_qualified=False, experimental_transfer_qualified=False,
        scope='Numerical state/cutoff consistency only; sampled reference means local checks, not global ODE replay. No continuous lifetime energy ledger'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fitted', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--fine-inputs',type=Path)
    parser.add_argument('--reference-mode',choices=('full','sampled'),default='full')
    args = parser.parse_args()
    run(args.fitted,args.output,args.inputs,args.fine_inputs,args.reference_mode)
