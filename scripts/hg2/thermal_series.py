"""Cross-cell HG2 thermal calibration on the qualified cylindrical network.

Only bath film coefficients are fitted. Material priors and independently
measured pulse resistance remain fixed. Selection uses inputs and continuity,
never temperature residuals. Held-out cells/conditions are scored after freeze.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from .thermal_calibrate import read_columns
from .thermal_network import ThermalNetwork
from .thermal_status import case, publish

EPOCH = 1665593100.


def bath_seed(value, groups):
    """Carry both learned bath coefficients forward; old single-bath seed works."""
    result = {g: float(value[str(g)] if isinstance(value, dict) else value) for g in groups}
    if not all(np.isfinite(h) and h > 0 for h in result.values()):
        raise ValueError('Invalid bath seed')
    return result


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def cell_prefix(path, days=12):
    """Read a bounded prefix; preserve source rows and report exclusions."""
    rows = []
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter=';'):
            t = float(row['timestamp_s'])
            if rows and t - rows[0][0] > days * 86400:
                break
            rows.append([t, float(row['i_raw_A']), float(row['t_cell_degC'])])
    data = np.asarray(rows)
    finite = np.isfinite(data).all(axis=1)
    quality = dict(prefix_rows=len(data), nonfinite_rows=int((~finite).sum()), prefix_days=days)
    data = data[finite]
    if len(data) < 2 or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f'Invalid source clock: {path}')
    data[:, 0] += EPOCH
    return data, quality


def select_window(data, pool, target_c, charge_a, discharge_a, duration=21600., not_before=0.):
    """First continuous six hours near the specified bath operating point."""
    cuts = np.r_[0, np.flatnonzero(np.diff(data[:, 0]) > 90) + 1, len(data)]
    for lo, hi in zip(cuts, cuts[1:]):
        segment = data[lo:hi]
        if len(segment) < 2 or segment[-1, 0] - segment[0, 0] < duration:
            continue
        bath = np.interp(segment[:, 0], pool[:, 0], pool[:, 1])
        # Scan in source order, on a 10-minute input-only grid.
        for start in np.arange(max(segment[0, 0], not_before), segment[-1, 0] - duration + 1, 600.):
            mask = (segment[:, 0] >= start) & (segment[:, 0] <= start + duration)
            window = segment[mask]
            if len(window) < 100 or window[0, 0] < pool[0, 0] or window[-1, 0] > pool[-1, 0]:
                continue
            if np.mean(abs(bath[mask] - target_c) < 1.) < .98:
                continue
            active = window[:, 1]
            if not (np.any(active >= .95 * charge_a) and np.any(active <= -.95 * discharge_a)):
                continue
            fit = (window[:, 0] - window[0, 0] >= 3600) & (window[:, 0] - window[0, 0] <= 14400)
            # Check-ups include short current pulses followed by hours of rest.
            # Both sustained branches must excite the FIT interval itself;
            # seeing one operation point at the end of a six-hour window is
            # insufficient to identify a heat-transfer coefficient.
            if np.mean(active[fit] >= .95 * charge_a) < .1 or np.mean(active[fit] <= -.95 * discharge_a) < .1:
                continue
            p = pool[(pool[:, 0] >= window[0, 0]) & (pool[:, 0] <= window[-1, 0])]
            if len(p) < 2 or np.max(np.diff(p[:, 0])) > 90:
                continue
            return window, np.interp(window[:, 0], pool[:, 0], pool[:, 1]) + 273.15
    raise ValueError(f'No continuous cycling window at {target_c} C, +{charge_a}/-{discharge_a} A')


def prepare(series_path, cells_dir, pools, output):
    series = json.loads(series_path.read_text())
    catalog = {item['cell_id']: item for item in series['cases']}
    selection = json.loads((cells_dir / 'selection.json').read_text())
    selected_paths = [cells_dir / name for name in selection['members']]
    if not all(p.is_file() and p.stat().st_size for p in selected_paths):
        raise ValueError('Incomplete archive extraction; all preselected cells are required')
    pool_data = {t: read_columns(path, ['timestamp', 't_pool_meas_degC']) for t, path in pools.items()}
    cases = []
    for path in sorted(selected_paths):
        cid = path.stem.removeprefix('cell_log_age_30s_')
        item = catalog[cid]
        cfg = item['configuration']
        target = int(cfg['age_temp'])
        data, quality = cell_prefix(path)
        pulse_path = series_path.parent / item['pulses']['path']
        if digest(pulse_path) != item['pulses']['output_sha256']:
            raise ValueError(f'Pulse checksum mismatch: {pulse_path}')
        with pulse_path.open() as stream:
            # OT check-up pulses use the after-discharge branch for both baths.
            # Keep that branch consistent; do not mix RT and OT protocol changes.
            pulses = [r for r in csv.DictReader(stream) if float(r['after_charge']) == 0
                      and abs(float(r['temperature_c']) - target) < 2
                      and float(r['at_room_temperature']) == 0]
        if not pulses:
            raise ValueError(f'Missing fresh resistance at operating temperature: {cid}')
        pulse = min(pulses, key=lambda r: float(r['timestamp_s']))
        resistance = float(pulse['resistance_10ms_ohm'])
        window, bath = select_window(data, pool_data[target][0], target,
                                     float(cfg['I_chg_max_cyc_A']), abs(float(cfg['I_dischg_max_cyc_A'])),
                                     not_before=float(pulse['timestamp_s']))
        metadata = dict(id=cid, split=item['split'], bath_target_c=target, resistance_ohm=resistance,
                        resistance_source=pulse, source_quality=quality,
                        absolute_start_timestamp_s=float(window[0, 0]),
                        inputs={str(p): digest(p) for p in (path, pulse_path)},
                        pool_path=str(pools[target]))
        times = window[:, 0] - window[0, 0]
        case_data = dict(time_s=times, current_a=window[:, 1], bath_k=bath, measured_k=window[:, 2] + 273.15)
        np.savez_compressed(output / (cid + '-input.npz'), **case_data)
        cases.append(dict(**metadata, **case_data))
    policy = dict(status='conditioned thermal series; not lifetime calibration', cases=[
        {k: v for k, v in c.items() if not isinstance(v, np.ndarray)} for c in cases],
        pool_sources={str(p): digest(p) for p in pools.values()},
        pool_quality={str(t): value[1] for t, value in pool_data.items()},
        fit='first window after fresh OT pulse with >=10% sustained nominal charge AND discharge in hours 1..4; replicates 1/2; first hour excluded; hours 4..6 temporal check',
        held_out='replicate 3 and asymmetric P042 current; never included in fitting',
        observation='KIT side/bottom surface sensor rule; core T is calculated',
        screening_thresholds=dict(rmse_k=.5, max_abs_k=1.5,
                                  status='engineering screening limits, not claimed sensor accuracy'),
        frozen='FSRI059 physical cylinder/steel C, k, complete contact law; measured first OT after-discharge R10ms at 50% SOC',
        limits='Conditioned initial homogeneous T; 30s sampled current; no entropic/polarization heat; no aging-rate update')
    (output / 'policy.json').write_text(json.dumps(policy, indent=2) + '\n')
    return cases


def scores(network, predicted, c, fit_end_s=14400.):
    residual = network.sensor(predicted) - c['measured_k']
    t, current = c['time_s'], c['current_a']
    masks = dict(fit=(t >= 3600) & (t <= fit_end_s), later_time=t > fit_end_s,
                 charge=(t >= 3600) & (current > .5), discharge=(t >= 3600) & (current < -.5),
                 rest=(t >= 3600) & (abs(current) < .1), all_scored=t >= 3600)
    return {key: dict(n=int(mask.sum()), rmse_k=float(np.sqrt(np.mean(residual[mask]**2))),
                      bias_k=float(np.mean(residual[mask])), max_abs_k=float(np.max(abs(residual[mask]))))
            for key, mask in masks.items() if mask.any()}


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    qualification = json.loads((args.qualification / 'checks.json').read_text())
    if qualification['status'] != 'passed':
        raise ValueError('Native thermal qualification required')
    mesh = json.loads((args.qualification / 'base-cuda.json').read_text())
    seed = json.loads(args.seed.read_text())['bath_h_w_per_m2_k']
    sources = [Path(__file__), Path(__file__).with_name('thermal_network.py'),
               Path(__file__).with_name('thermal_fixture.py'), args.qualification / 'base-cuda.json',
               args.qualification / 'checks.json', args.series]
    (output / 'source-hashes.json').write_text(json.dumps({str(p): digest(p) for p in sources}, indent=2) + '\n')
    publish(output, status='preparing', stage='Cross-cell physical thermal calibration', cases=[],
            assessment='Preparing independent cells and measured 25/40 C bath histories; material priors fixed.')
    cases = prepare(args.series, args.cells, {25: args.pool25, 40: args.pool40}, output)
    if not cases:
        raise ValueError('No cells selected')
    groups = sorted(set(c['bath_target_c'] for c in cases))
    seed_values = bath_seed(seed, groups)
    train = [c for c in cases if c['split'] == 'fit']
    history = []
    started = time.monotonic()

    def replay(c, h):
        network = ThermalNetwork(mesh, bath_scale=h / 100.)
        predicted = network.replay(c['time_s'], c['current_a'], c['bath_k'], c['resistance_ohm'], c['measured_k'][0])
        if not np.isfinite(predicted).all() or np.max(predicted) > 373.15:
            raise ValueError('Intact thermal domain exceeded')
        return network, predicted

    # Archive untouched seed performance BEFORE fitting on additional cells.
    baseline = {}
    for c in cases:
        n, p = replay(c, seed_values[c['bath_target_c']])
        baseline[c['id']] = scores(n, p, c)
    (output / 'seed-scores.json').write_text(json.dumps(baseline, indent=2) + '\n')

    def evaluate(log_h):
        coefficients = dict(zip(groups, np.exp(log_h)))
        residuals, displayed = [], []
        for c in train:
            n, p = replay(c, coefficients[c['bath_target_c']])
            mask = (c['time_s'] >= 3600) & (c['time_s'] <= 14400)
            residuals.append((n.sensor(p)[mask] - c['measured_k'][mask]) / np.sqrt(mask.sum()))
            displayed.append(case(n, c['time_s'], p, c['current_a'], c['bath_k'], c['id'],
                                  f"FIT, {c['bath_target_c']} C bath; physical surface observation; core calculated", c['measured_k']))
        residual = np.concatenate(residuals)
        rmse = float(np.sqrt(np.sum(residual**2) / len(train)))
        history.append(dict(evaluation=len(history)+1, h={str(k): float(v) for k, v in coefficients.items()}, rmse_k=rmse))
        publish(output, status='running', stage='Shared bath coefficients; fixed shell/contents physics', cases=displayed,
                assessment=f'{len(train)} fit cells; RMSE {rmse:.3f} K; evaluation {len(history)}. Other cells/conditions withheld.')
        return residual

    fitted = least_squares(evaluate, np.log([seed_values[g] for g in groups]), bounds=np.log([5., 1000.]),
                           diff_step=.001, ftol=1e-5, xtol=1e-5, gtol=1e-5, max_nfev=20)
    coefficients = dict(zip(groups, np.exp(fitted.x)))
    frozen = dict(status='thermal candidate; not promoted HG2 chemistry',
                  bath_h_w_per_m2_k={str(k): float(v) for k, v in coefficients.items()},
                  material_prior='FSRI059 unchanged', seed=str(args.seed), seed_sha256=digest(args.seed),
                  qualification=str(args.qualification), success=bool(fitted.success))
    (output / 'frozen-candidate.json').write_text(json.dumps(frozen, indent=2) + '\n')
    results, displayed = {}, []
    for c in cases:
        n, p = replay(c, coefficients[c['bath_target_c']])
        results[c['id']] = dict(split=c['split'], scores=scores(n, p, c))
        np.savez_compressed(output / (c['id'] + '-trajectory.npz'), predicted_k=p)
        displayed.append(case(n, c['time_s'], p, c['current_a'], c['bath_k'], c['id'],
                              f"{c['split']}, {c['bath_target_c']} C; shell NTC comparison, calculated core", c['measured_k']))
    summary = {s: float(np.sqrt(np.mean([v['scores']['all_scored']['rmse_k']**2 for v in results.values() if v['split'] == s])))
               for s in sorted(set(v['split'] for v in results.values()))}
    report = dict(status='completed conditioned cross-cell thermal fit', calibration_complete=False,
                  cases=results, aggregate_rmse_k=summary, history=history, wall_s=time.monotonic()-started,
                  thermal_screen_passed=all(v['scores']['all_scored']['rmse_k'] <= .5 and
                                           v['scores']['all_scored']['max_abs_k'] <= 1.5 for v in results.values()),
                  remaining='Native replay at changed boundaries; quantify missing heat before lifetime aging identification')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    publish(output, status='cross-cell thermal candidate', stage='Frozen coefficients: checking other HG2 cells and currents', cases=displayed,
            assessment='; '.join(f'{k}: {v:.3f} K' for k, v in summary.items()) + '. Native replay pending; aging unchanged.')
    print(json.dumps(dict(coefficients=frozen, aggregate_rmse_k=summary), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('series', 'cells', 'pool25', 'pool40', 'qualification', 'seed', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
