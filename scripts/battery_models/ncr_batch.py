"""Sequential model-specific protocol fits, frozen before other-cell checks."""
import argparse
import json
from pathlib import Path
import time

from . import ncr18650b as source, ncr18650b_cycling as cycling
from . import ncr18650b_development as development
from .sources import digest, save


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    policy = Path(plan['split_policy'])
    if digest(policy) != plan['split_sha256']:
        raise ValueError('Original whole-cell split changed')
    output.mkdir(parents=True, exist_ok=False)
    save(output/'plan.json', plan)
    for name in ('ncr_batch.py','ncr18650b.py','ncr18650b_cycling.py','ncr18650b_development.py','sources.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    status = dict(kind='calendar_capacity', model=source.MODEL, run=output.name, cases=[],
                  status='running', stage='Waiting for verified source',
                  holdout='Final physical cells are excluded', assessment='One frozen fit per actual protocol, then another-cell development check')
    save(output/'status.json', status)
    link = Path('data/calibration/model-electrical-live/status.json')
    temp = link.with_name('status.ncr.tmp'); temp.unlink(missing_ok=True)
    temp.symlink_to((output/'status.json').resolve()); temp.replace(link)
    reports = {}
    root = Path(plan['source'])
    for job in plan['jobs']:
        protocol = job['expected_protocol']
        folder = output/protocol; folder.mkdir()
        status.update(stage='Acquire and verify '+protocol)
        save(output/'status.json', status)
        # Wait only for the separate bounded downloader's verified publication.
        # This does not read any target observations or final-validation cells.
        deadline = time.monotonic()+7200
        while True:
            manifest = json.loads((root/'source-manifest.json').read_text())
            entries = {r['path']:r for r in manifest['files']}
            if all(entries[r['path']]['status']=='verified' for r in job['files']):
                break
            if time.monotonic()>deadline:
                raise TimeoutError('Acquisition not complete: '+protocol)
            time.sleep(5)
        try:
            status.update(stage='Fit '+protocol+' from its training cell')
            save(output/'status.json', status)
            source.prepare(root, policy, folder/'fit-source', [job['fit_cell']])
            case = json.loads((folder/'fit-source'/(job['fit_cell']+'.json')).read_text())
            if case['protocol'] != protocol:
                raise ValueError('Actual HDF protocol differs from planned identifier: '+case['protocol'])
            if case['condition']['kind'] != 'cycling':
                # Keep the additional calendar condition for the shared-calendar
                # stage; never force it into a cycle-throughput loss law.
                source.prepare(root, policy, folder/'development-source', [job['development_cell']])
                reports[protocol] = dict(status='calendar inputs prepared; shared-law update pending', folder=str(folder))
                save(output/'report.json', reports)
                continue
            cycling.run(folder/'fit-source', folder/'fit', protocol)
            frozen = folder/'fit/frozen-candidate.json'
            before = digest(frozen)
            source.prepare(root, policy, folder/'development-source', [job['development_cell']])
            results = development.evaluate(frozen, folder/'development-source', folder/'development')
            if digest(frozen) != before:
                raise ValueError('Parameters changed after freeze')
            reports[protocol] = dict(status='fit and other-cell development complete', profile=str(frozen),
                profile_sha256=before, results=results,
                development_screen_passed=all(r['rmse_fraction']<=.025 and r['max_abs_fraction']<=.05 for r in results.values()),
                final_validation_opened=False)
            for path in (folder/'fit/status.json', folder/'development/status.json'):
                for curve in json.loads(path.read_text())['cases']:
                    # The UI kind expects elapsed physical days, not a mixed
                    # abscissa of days and charge-throughput cycle counts.
                    if 'days' not in curve:
                        dev = json.loads((folder/'development-source'/(job['development_cell']+'.json')).read_text())
                        curve['days'] = [r['days'] for r in dev['references']]
                    status['cases'].append(curve)
            print(protocol, json.dumps(reports[protocol]), flush=True)
        except (ValueError, KeyError) as error:
            reports[protocol] = dict(status='input or fit rejected', error=str(error), folder=str(folder))
            save(folder/'failure.json', reports[protocol])
            print('FAILED', protocol, str(error), flush=True)
        save(output/'report.json', reports)
        save(output/'status.json', status)
    status.update(status='batch complete; qualification remains per protocol', stage='All acquired protocol pairs evaluated')
    save(output/'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); run(args.plan, args.output)
