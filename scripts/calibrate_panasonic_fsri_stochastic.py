#!/usr/bin/env python3
"""Fresh CUDA calibration campaign with one frozen Panasonic cell and stochastic rupture.

No cached trajectories, Python evolution, cell-material fitting, time shifts or
cooling-first promotion. A retained apparatus seed is replayed before bounded
apparatus adjustments. All candidates and rejected prefixes remain on disk.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np
from fsri30_data import load
from fsri30_wave_fit import reference, assess_fields
from panasonic_fsri_consistency import prepare_fixture, require_frozen_cell, signature
from calibrate_ncr18650b_runaway_cuda import build_ncr_ul9540a_experiment
from performance.resource_guard import require_limits

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / 'examples/contracts/batteries/panasonic-ncr18650b.json'
SEED = ROOT / 'data/development/fsri30-ncr18650b-unified-20261123-r1/trial-004-ncr18650b-v4-t0-289k/contract.json'
PROTECTED = ROOT / 'examples/contracts/module-4x4.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def append_observation(rows, row):
    if rows and row['time_s'] <= rows[-1]['time_s']:
        # The native probe republishes its final state with a new wall clock.
        physical = lambda r: {k:v for k,v in r.items() if k != 'wall_s'}
        if row['time_s'] == rows[-1]['time_s'] and physical(row) == physical(rows[-1]):
            return
        raise ValueError('Trajectory is unordered or has conflicting states at one time')
    rows.append(row)


def observations(raw_rows):
    rows = []
    for row in raw_rows:
        if 'batteries' in row:
            append_observation(rows,row)
    return rows


def features(rows, contract, ref=None):
    rows = observations(rows)
    t = np.asarray([r['time_s'] for r in rows])
    ids = sorted(rows[0]['batteries'])
    ledger = {k: max(abs(r[k]) for r in rows) for k in
              ('thermal_residual_j', 'chemical_residual_j', 'mass_residual_kg', 'oxygen_residual_kg')}
    masses = {b['id']: contract['battery_models'][0]['contents']['conversion']['mass_kg']
              for b in contract['assembly']['batteries']}
    events, peaks = [], {}
    for key in ids:
        v = np.asarray([r['batteries'][key]['c'] for r in rows])
        reacted = np.asarray([r['batteries'][key]['R2_reacted_kg'] for r in rows])
        hits = np.flatnonzero(reacted >= .1 * masses[key])
        if len(hits):
            i = int(hits[0]); when = float(t[i]) if i == 0 else float(np.interp(.1*masses[key], reacted[i-1:i+1], t[i-1:i+1]))
            events.append(dict(cell=key, time_s=when))
        i = int(np.argmax(v)); peaks[key] = dict(time_s=float(t[i]), temperature_c=float(v[i]))
    events.sort(key=lambda e: (e['time_s'], e['cell']))
    result = dict(end_s=float(t[-1]), ledgers=ledger, conversion_events=events,
                  reacted_cells=len(events), cascade=len(events) >= 2, peaks=peaks,
                  minimum_regular_step_s=min((r['minimum_regular_step_s'] for r in rows if r['minimum_regular_step_s'] > 0), default=None))
    limits = dict(thermal_residual_j=1e-4, chemical_residual_j=1e-4,
                  mass_residual_kg=1e-10, oxygen_residual_kg=1e-10)
    floor = contract['numerics']['simulation'].get('minimum_dt_s', 0.)
    result['numerical_constraints_passed'] = bool(
        all(np.isfinite(ledger[k]) and ledger[k] <= limit for k, limit in limits.items())
        and (not floor or result['minimum_regular_step_s'] is not None
             and result['minimum_regular_step_s'] >= floor-1e-10))
    if ref is not None:
        values = np.asarray([[r['batteries'][key]['c']+273.15 for key in ids] for r in rows])
        result['waves'] = assess_fields(t, values, ids, ref)
    else:
        shell = np.asarray([r['shells_c']['B:case:+x'] for r in rows])
        vent = next((r for r in rows if r['all_open_channel_area_m2'] > 1e-12), None)
        rates = np.diff(shell)/np.diff(t)
        hits = np.flatnonzero(rates >= 1.)
        onset = int(hits[0])+1 if len(hits) else None
        b = rows[-1]['batteries']['B']; conv = contract['battery_models'][0]['contents']['conversion']
        evaporated = b['evaporated_kg']-b['condensed_kg']
        net = b['R2_j']/1000 - evaporated*conv['volatile_phase']['latent_j_per_kg']/1000
        result['single_cell'] = dict(T_vent_c=vent['shells_c']['B:case:+x'] if vent else None,
            T_runaway_c=float(shell[onset]) if onset is not None else None,
            onset_definition='First shell slope >=1 K/s; vent transients can trigger this diagnostic, so it is not a chemically confirmed runaway onset',
            T_shell_peak_c=float(shell.max()), net_incell_kj=net,
            gas_vapor_g=1000*(evaporated+b['R2_generated_gas_kg']),
            Run050_relative_error=abs(net-62.3564758640447)/62.3564758640447,
            Run051_relative_error=abs(net-58.405236661342165)/58.405236661342165)
    return result


def completed_replay(folder, probe, contract, end):
    """Reassess a completed replay only when binary and full input are identical.

    This never resumes an interrupted trajectory or transfers state to a new
    core. FSRI candidates still start at zero. The source remains immutable.
    """
    folder = folder.resolve()
    state = json.loads((folder/'status.json').read_text())
    if state.get('status') != 'complete' or not state.get('started_from_zero'):
        raise ValueError('Only a completed, full-from-zero replay may be reassessed')
    if state.get('probe_sha256') != sha(probe):
        raise ValueError('Completed replay belongs to a different native binary; recompute from zero')
    source_contract = folder/'contract.json'
    if (state.get('contract_sha256') != sha(source_contract) or
            json.loads(source_contract.read_text()) != contract or state.get('end_s') != end):
        raise ValueError('Completed replay input or horizon differs; recompute from zero')
    raw = folder/'trajectory.jsonl'
    with raw.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    samples = observations(rows)
    if not samples or samples[0]['time_s'] != 0. or samples[-1]['time_s'] < end-1e-6:
        raise ValueError('Completed replay trajectory is incomplete')
    score = features(rows, contract)
    if not score['numerical_constraints_passed']:
        raise ValueError('Completed replay violates numerical constraints')
    score.update(completed_full_horizon=True, rejected_prefix_reason=None)
    return score, dict(source=str(folder), probe_sha256=sha(probe),
                      contract_sha256=sha(source_contract), trajectory_sha256=sha(raw),
                      same_binary_and_input=True, reassessed=True, independent_validation=False)


def replay(probe, contract, end, folder, ref=None):
    folder.mkdir(exist_ok=False)
    save(folder/'contract.json', contract)
    rows = []
    rejected_reason = None
    start = time.monotonic()
    state = dict(status='running', pid=os.getpid(), probe_sha256=sha(probe), contract_sha256=sha(folder/'contract.json'),
                 started_from_zero=True, end_s=end, calibrated=False, independent_validation=False)
    save(folder/'status.json', state)
    with (folder/'trajectory.jsonl').open('x') as raw, (folder/'stderr.log').open('x') as err:
        process = subprocess.Popen([str(probe), str(folder/'contract.json'), str(end)], stdout=subprocess.PIPE,
                                   stderr=err, text=True, env={k:v for k,v in os.environ.items() if not k.startswith('BATTERY_')})
        try:
            last_report = 0.
            for line in process.stdout:
                raw.write(line); raw.flush()
                r = json.loads(line)
                if 'batteries' not in r: continue
                append_observation(rows,r)
                if time.monotonic()-last_report >= 20:
                    state['progress'] = dict(time_s=r['time_s'], wall_s=time.monotonic()-start)
                    save(folder/'status.json', state); print(folder.name, state['progress'], flush=True)
                    last_report = time.monotonic()
                    if ref is not None and rejected_reason is None and r['time_s'] >= 1650:
                        ids = sorted(r['batteries'])
                        times = np.asarray([sample['time_s'] for sample in rows])
                        values = np.asarray([[sample['batteries'][key]['c']+273.15 for key in ids]
                                             for sample in rows])
                        waves = assess_fields(times, values, ids, ref)
                        if waves['accepted'] is False:
                            rejected_reason = waves['reason']
                            state['reason'] = rejected_reason
                            save(folder/'status.json', state)
                            print(folder.name, 'rejecting burst prefix:', rejected_reason, flush=True)
                            process.send_signal(signal.SIGTERM)
            code = process.wait()
        except BaseException:
            state.update(status='interrupted', wall_s=time.monotonic()-start,
                         reason='stopped before a complete assessment; raw prefix preserved')
            save(folder/'status.json', state)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
    if not rows or (rejected_reason is None and (code or rows[-1]['time_s'] < end-1e-6)):
        state.update(status='failed', returncode=code); save(folder/'status.json',state)
        raise RuntimeError(f'CUDA replay failed: {folder}; inspect preserved stderr/prefix')
    score = features(rows, contract, ref)
    score['completed_full_horizon'] = bool(rows[-1]['time_s'] >= end-1e-6)
    score['rejected_prefix_reason'] = rejected_reason
    save(folder/'assessment.json', score)
    if not score['numerical_constraints_passed']:
        state.update(status='rejected', reason='strict ledger or minimum-step constraint failed')
        save(folder/'status.json', state)
        raise RuntimeError(f'Numerical constraints failed: {folder}; no parameter search allowed')
    state.update(status='rejected' if rejected_reason else 'complete',
                 wall_s=time.monotonic()-start, assessment='assessment.json')
    save(folder/'status.json',state)
    print(folder.name, json.dumps({k:v for k,v in score.items() if k not in ('peaks','waves')}), flush=True)
    return score


def add_hex_can_coupling(candidate, eps_can, g_contact_w_per_k):
    """Add touching-cylinder direct radiation on all 69 hex 18 mm pairs respecting port view-factor sum <= 1."""
    bats = candidate['assembly']['batteries']
    ifaces = candidate['assembly']['interfaces']
    added = 0
    for i in range(len(bats)):
        for j in range(i + 1, len(bats)):
            a, b = bats[i], bats[j]
            pa, pb = a['pose']['position_m'], b['pose']['position_m']
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            if (dx * dx + dy * dy) ** 0.5 >= 0.020:
                continue
            if abs(dx) >= abs(dy):
                fa, fb = ('+x', '-x') if dx >= 0 else ('-x', '+x')
                # Two staggered neighbors share one ±x quadrant face (area ~9.19e-4 m^2).
                exchange_area_m2 = 4.20e-4
            else:
                fa, fb = ('+y', '-y') if dy >= 0 else ('-y', '+y')
                # One direct neighbor faces the ±y quadrant face (from fsri30-direct-can-view-v1).
                exchange_area_m2 = 7.85e-4
            port_a = f"{a['id']}:case:{fa}:outer"
            port_b = f"{b['id']}:case:{fb}:outer"
            if eps_can > 0.:
                ifaces.append({
                    'id': f"can-rad:{a['id']}--{b['id']}",
                    'port_a': port_a,
                    'port_b': port_b,
                    'material_a': 'steel',
                    'material_b': 'steel',
                    'interface_material': 'can-view-radiation',
                    'radiation': {
                        'exchange_area_m2': exchange_area_m2,
                        'effective_emissivity': eps_can,
                        'temperature_limit_k': 4000.0,
                    },
                })
            added += 1
    return added


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--probe', type=Path, default=ROOT/'build/dev/battery_sim_chemistry_calibration_probe')
    ap.add_argument('--max-trials', type=int, default=3)
    ap.add_argument('--scales', type=str, default='1.0,0.75,1.25',
                    help='Comma-separated apparatus gas-to-shell heat-exchange scales (both h and c4) to evaluate')
    ap.add_argument('--c4-scales', type=str, default=None,
                    help='Optional comma-separated radiative c4-only scales (keeps convective h fixed at 1.0 to preserve primary warmup)')
    ap.add_argument('--h-c4-pairs', type=str, default=None,
                    help='Optional comma-separated h_scale:c4_scale pairs (e.g. 2.1:0.49,2.1:0.47)')
    ap.add_argument('--can-coupling', type=str, default=None,
                    help='Optional comma-separated h_scale:c4_scale:eps_can:g_contact tuples for direct can-to-can heat transfer')
    ap.add_argument('--residue-ox', type=str, default=None,
                    help='Optional rate_per_s:heat_j_per_kg[:reference_k[:activation_j_per_mol]] for O2-limited post-runaway residue smoldering')
    ap.add_argument('--end-s', type=float, default=3600.)
    ap.add_argument('--single-cell-replay', type=Path,
                    help='Reassess an already complete single-cell replay with identical binary and full input')
    a=ap.parse_args()
    require_limits()
    if os.environ.get('BATTERY_RESOURCE_GUARDED') != '1':
        ap.error('launch through scripts/performance/run_guarded.sh; no unguarded calibration allowed')
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    out=a.output.resolve(); out.mkdir(exist_ok=False, parents=True)
    if a.max_trials < 1 or a.end_s < 2220: raise ValueError('Need a full first-two-wave horizon and at least one candidate')
    cell=json.loads(CELL.read_text()); seed=json.loads(SEED.read_text())
    data, experiment=load(); ref=reference(data)
    protected=sha(PROTECTED)
    probe=out/('probe-'+sha(a.probe)[:16]); shutil.copy2(a.probe,probe)
    manifest=dict(operator='stochastic_plate',cell_sha256=sha(CELL),seed=str(SEED),seed_sha256=sha(SEED),
        native_sha256=sha(probe),protected_contract_sha256=protected,experiment_csv_sha256=experiment['csv_sha256'],
        parameter_seed_only=True,cached_trajectory=bool(a.single_cell_replay),fsri_cached_trajectory=False,
        policy='explosion-priority; missing cascade or wave error >100s rejects; target <=10s',
        frozen=['cell contents','cell shell','canonical vent law','gas topology','minimum step','strict ledgers'],
        fitted=['apparatus gas-to-shell heat-exchange scale'],
        independent_validation=False,calibrated=False)
    save(out/'manifest.json',manifest);save(out/'reference-waves.json',ref);save(out/'cell.json',cell)
    single=build_ncr_ul9540a_experiment(json.loads((ROOT/'examples/contracts/laboratory-demo.json').read_text()),cell)
    if a.single_cell_replay:
        single_score,provenance=completed_replay(a.single_cell_replay,probe,single,2400.)
        save(out/'single-cell-reassessment.json',dict(provenance,assessment=single_score))
        print('single-cell: reassessed complete replay of identical binary/input',flush=True)
    else:
        single_score=replay(probe,single,2400.,out/'single-cell')
    base=prepare_fixture(seed,cell,str(SEED)); history=[]
    if a.can_coupling is not None:
        specs=[tuple(float(x) for x in p.split(':')) for p in a.can_coupling.split(',') if p.strip()]
    elif a.h_c4_pairs is not None:
        specs=[tuple(float(x) for x in p.split(':')) + (0.0, 0.0) for p in a.h_c4_pairs.split(',') if p.strip()]
    elif a.c4_scales is not None:
        specs=[(1.0, float(s), 0.0, 0.0) for s in a.c4_scales.split(',') if s.strip()]
    else:
        specs=[(float(s), float(s), 0.0, 0.0) for s in a.scales.split(',') if s.strip()]
    if not specs or any(h <= 0 or c4 <= 0 or eps < 0 or g < 0 for h, c4, eps, g in specs):
        raise ValueError('scales must contain positive h/c4 and non-negative eps/g')
    for i,(h_scale, c4_scale, eps_can, g_contact) in enumerate(specs[:a.max_trials]):
        candidate=copy.deepcopy(base)
        for contact in candidate['assembly']['gas_network']['thermal_contacts']:
            law=contact.get('heat_exchange')
            if law:
                law['h_w_per_m2_k']*=h_scale
                law['c4_w_per_m2_k4']*=c4_scale
        can_pairs = add_hex_can_coupling(candidate, eps_can, g_contact) if (eps_can > 0 or g_contact > 0) else 0
        require_frozen_cell(candidate,cell)
        if a.residue_ox is not None:
            parts = [float(x) for x in a.residue_ox.split(':')]
            ro = dict(rate_per_s=parts[0], heat_j_per_kg=parts[1],
                      reference_k=parts[2] if len(parts) > 2 else 700.0,
                      activation_j_per_mol=parts[3] if len(parts) > 3 else 80000.0,
                      o2_per_kg=2.667)
            candidate['battery_models'][0]['contents']['conversion']['residue_oxidation'] = ro
        candidate['metadata']['apparatus_trial']=dict(
            gas_shell_h_scale=h_scale, gas_shell_c4_scale=c4_scale,
            can_view_emissivity=eps_can, can_contact_w_per_k=g_contact, can_pairs=can_pairs,
            residue_oxidation=a.residue_ox,
            scope='FSRI apparatus + candidate residue oxidation; not promoted to catalog yet')
        candidate['numerics']['simulation']['duration_s']=a.end_s
        score=replay(probe,candidate,a.end_s,out/f'trial-{i:03d}',ref)
        row=dict(trial=i,apparatus_h_scale=h_scale,apparatus_c4_scale=c4_scale,
                 can_view_emissivity=eps_can,can_contact_w_per_k=g_contact,assessment=score)
        wave=score['waves']; row['burst_qualified']=bool(score['cascade'] and wave['accepted'] and wave['timing_target_met'])
        history.append(row);save(out/'history.json',history)
        if sha(PROTECTED)!=protected or sha(CELL)!=manifest['cell_sha256']: raise RuntimeError('Frozen input changed during campaign')
        if row['burst_qualified']: break
    save(out/'report.json',dict(manifest,single_cell=single_score,history=history,
        burst_qualified=any(r['burst_qualified'] for r in history),
        calibrated=False,status='burst-qualified candidate; further boundary/numerical checks required' if any(r['burst_qualified'] for r in history) else 'REJECTED: retained seed and bounded apparatus search did not qualify the collective burst'))


if __name__=='__main__': main()
