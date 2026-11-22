"""Check 60/30-second forcing convergence of a frozen transfer screen."""
import argparse
import json
from pathlib import Path
import shutil

from .diffusion_aging_model import FrozenDiffusionAging, read_profile
from .ncr_frozen_campaign import KNOWN, evaluate, prepare_inputs
from .sources import save, digest


def select(campaign):
    reports = json.loads((campaign/'report.json').read_text())
    # Select the largest charge-throughput history per new protocol, plus
    # every new pointwise-passing cell. No fitting/target changes follow.
    selected, protocols = set(), {}
    for row in reports:
        cell = row['cell']
        if cell in KNOWN:
            continue
        metadata = json.loads((campaign/cell/'metadata.json').read_text())
        throughput = metadata['references'][-1]['positive_nominal_charges']
        previous = protocols.get(row['protocol'])
        if previous is None or throughput > previous[0]:
            protocols[row['protocol']] = (throughput, cell)
        if row['second']['points'] and row['second']['max_abs_ah'] <= .1:
            selected.add(cell)
    selected.update(value[1] for value in protocols.values())
    return sorted(selected)


def run(campaign, output, cells=None):
    output.mkdir(parents=True, exist_ok=False)
    frozen, _ = read_profile(campaign/'profile.json')
    selection = ('Explicit representative cell set' if cells else
                 'Largest-throughput new cell per protocol plus all pointwise-passing new cells')
    cells = cells or select(campaign)
    source = output/'source'; source.mkdir()
    for name in ('ncr_transfer_refinement.py','ncr_frozen_campaign.py','state_aging_pair.py',
                 'diffusion_aging_model.py','diffusion_aging_observation.py','maturation.py',
                 'maturation_kernel.cpp','charge_diffusion.py','repeat_access_data.py'):
        shutil.copyfile(Path(__file__).with_name(name),source/name)
    save(output/'plan.json', dict(campaign=str(campaign), profile_sha256=digest(campaign/'profile.json'),
         cells=cells, selection=selection,
         coefficient_changes=False, final_opened=False, max_difference_ah=.001))
    model = FrozenDiffusionAging(frozen, output/'kernel')
    reports = []
    for number, cell in enumerate(cells):
        folder = output/cell; folder.mkdir()
        original = json.loads((campaign/cell/'report.json').read_text())
        initial = json.loads((campaign/cell/'initial.json').read_text())
        observations = json.loads((campaign/cell/'observations.json').read_text())['rows']
        input_metadata = json.loads((campaign/cell/'inputs'/(cell+'-input.json')).read_text())
        lower, upper = input_metadata.get('histogram_voltage_bounds_v', [1.,4.6])
        case = prepare_inputs(folder/'inputs', campaign/cell/'metadata.json', bin_seconds=30.,
                              voltage_lower_v=lower, voltage_upper_v=upper)
        fine, refused, ledger = evaluate(model, case, initial, observations)
        by_key = {(r['reference'], r['repeat']):r for r in fine}
        differences = []
        for row in original['predictions']:
            key = (row['reference'], row['repeat'])
            if key in by_key:
                differences.append(dict(reference=key[0], repeat=key[1],
                    capacity_difference_ah=by_key[key]['predicted_capacity_ah']-row['predicted_capacity_ah'],
                    event_unchanged=by_key[key]['event']==row['event']))
        maximum = max((abs(r['capacity_difference_ah']) for r in differences), default=0.)
        passed = (not refused and len(differences)==len(original['predictions']) and maximum<.001
                  and all(r['event_unchanged'] for r in differences)
                  and ledger['persistent_monotone'] and ledger['minimum_stock']>=0
                  and ledger['stock_residual']<1e-12)
        result = dict(cell=cell, protocol=original['protocol'], max_difference_ah=maximum,
                      passed=passed, ledger=ledger, refused=refused, differences=differences,
                      predictions=fine)
        save(folder/'report.json', result)
        reports.append({k:v for k,v in result.items() if k not in ('predictions','differences')})
        save(output/'report.json', reports)
        print(number+1, len(cells), cell, 'max Ah', maximum, 'passed', passed, flush=True)
        del case
        model.simulator._forcing.clear()
    save(output/'summary.json', dict(cells=len(cells), passed=all(r['passed'] for r in reports),
         max_difference_ah=max((r['max_difference_ah'] for r in reports),default=0.),
         scope='Forcing-grid convergence of selected transfer histories only; not experimental validation'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--cells',nargs='+')
    args=parser.parse_args();run(args.campaign,args.output,args.cells)
