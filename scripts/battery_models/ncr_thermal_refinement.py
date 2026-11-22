"""Frozen aging candidate: forcing-grid and integration refinement.

The detailed measured history is an independent numerical check, never a
second set of fitted coefficients. Final validation cells remain sealed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr_thermal_inputs import load
from .ncr_charge_excursions import attach
from .thermal_maturation import Simulator, observe
from .sources import save, digest


def compare(profile, coarse, fine, coarse_excursions, fine_excursions, cells, output, coarse_calendar=None, fine_calendar=None, coarse_pulse=None, fine_pulse=None):
    output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(profile.read_text())
    if bool(frozen.get('pulse_exposure'))!=bool(coarse_pulse) or bool(coarse_pulse)!=bool(fine_pulse):raise ValueError('Pulse refinement/profile mismatch')
    coefficients = np.array(frozen['parameters'])
    solver = Simulator(output/'kernel', frozen.get('shared_calendar_feedback', False),age_structured=frozen.get('age_structured'),thermal_recovery=frozen.get('thermal_recovery',False),initial_reference_boundary=frozen.get('initial_reference_boundary',False),recombination_complement=frozen.get('recombination_complement',False))
    observer=None
    if 'dynamic_electrical' in frozen:
        from .dynamic_aging_observation import Observation
        from .thermal_charge_diffusion import Circuit
        observer=Observation(Circuit(output/'electrical-kernel'),frozen['dynamic_electrical'],frozen.get('age_transport_law','exponential'),frozen.get('dynamic_voltage_boundary','forced-source'))
    report = dict(profile=str(profile), profile_sha256=digest(profile), source_sha256=digest(Path(__file__)),
                  coarse=str(coarse), fine=str(fine), coarse_pulse=str(coarse_pulse) if coarse_pulse else None, fine_pulse=str(fine_pulse) if fine_pulse else None, coarse_calendar=str(coarse_calendar) if coarse_calendar else None,fine_calendar=str(fine_calendar) if fine_calendar else None,cells=[], final_opened=False)
    for cell in cells:
        predictions = []
        for grid_index, (inputs, excursions, calendar, pulse) in enumerate(((coarse, coarse_excursions, coarse_calendar, coarse_pulse), (fine, fine_excursions, fine_calendar, fine_pulse))):
            case = attach(load(inputs, cell), excursions, inputs)
            if calendar:
                from .ncr_calendar_quadrature import attach as attach_calendar
                attach_calendar(case, calendar, inputs)
            if pulse:
                from .ncr_pulse_exposure import attach as attach_pulse
                attach_pulse(case, pulse, inputs, frozen['dynamic_electrical'])
            if case['role'] == 'final_validation':
                raise ValueError('Sealed cell')
            if observer:
                observer.attach(case)
            state = solver.history(coefficients, case, frozen, tolerance=1e-10)
            prediction = observe(coefficients, case, frozen, state)
            # Retain observation-sized evidence only. Full coarse/fine forcing
            # histories need not coexist, and no preceding cell is retained.
            predictions.append(dict(observations=case['observations'],
                capacity=prediction['capacity_ah'].copy(), event=prediction['event'].copy(),
                persistent=state['persistent'][prediction['positions']].copy()))
            if grid_index == 1:
                refined_state = solver.history(coefficients, case, frozen, tolerance=2e-11)
                refined = observe(coefficients, case, frozen, refined_state)
                row = dict(cell=cell,
                    capacity_tolerance_max_ah=float(max(abs(refined['capacity_ah']-prediction['capacity_ah']))),
                    stock_residual=float(max(abs(state['available']+state['persistent']+state['labile']-1))),
                    minimum_stock=float(min(state['available'].min(), state['labile'].min())),
                    persistent_monotone=bool(np.all(np.diff(state['persistent'])>=0)))
                refined_events_equal = bool(np.array_equal(prediction['event'], refined['event']))
                if 'mature' in state:
                    row.update(minimum_young=float(state['young'].min()), minimum_mature=float(state['mature'].min()),
                        irreversible_monotone=bool(np.all(np.diff(state['persistent']+state['mature'])>=-1e-14)))
                del refined_state, refined
            del case, state, prediction
        p0, p1 = predictions
        if p0['observations'] != p1['observations']:
            raise ValueError('Observation identity changed with grid')
        difference = p1['capacity'] - p0['capacity']
        row.update(capacity_grid_max_ah=float(max(abs(difference))),
            capacity_grid_rmse_ah=float(np.sqrt(np.mean(difference**2))),
            cutoff_events_equal=bool(np.array_equal(p0['event'], p1['event'])) and refined_events_equal,
            persistent_grid_max=float(max(abs(p0['persistent']-p1['persistent']))))
        report['cells'].append(row)
        save(output/'report.json', report)
        print(row, flush=True)
        del predictions, p0, p1, difference



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    for name in ('profile','coarse','fine','coarse-excursions','fine-excursions'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--cells',nargs='+',required=True)
    parser.add_argument('--coarse-calendar',type=Path);parser.add_argument('--fine-calendar',type=Path);parser.add_argument('--coarse-pulse',type=Path);parser.add_argument('--fine-pulse',type=Path)
    args=parser.parse_args()
    compare(args.profile,args.coarse,args.fine,args.coarse_excursions,args.fine_excursions,args.cells,args.output,args.coarse_calendar,args.fine_calendar,args.coarse_pulse,args.fine_pulse)
