"""Small CC/rest observations from already exposed NCR checkups, original time."""
import json
from pathlib import Path
import h5py
import numpy as np

from .ncr18650b import Source
from .sources import digest
from .state_aging_pair import BASE


def load(cell, initial_only=False, *, metadata_path=None, repeats=(0,1), boundary_refusals=None, temperature_history=False, boundary_history=False):
    source = Source(Path('data/experiments/panasonic-ncr18650b-vvirtual-v1'),
                    Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json'))
    path = source.checked(cell)
    protocol = 'L217' if cell in ('2_117', '2_118') else 'L224'
    metadata = Path(metadata_path) if metadata_path else BASE/protocol/'sources'/(cell+'.json')
    data = json.loads(metadata.read_text())
    protocol = data['protocol']
    if digest(path) != data['source_sha256']: raise ValueError('Source identity changed')
    tests = {r['test']: r for r in data['tests']}; rows = []
    with h5py.File(path) as f:
        for ref in data['references'][:1] if initial_only else data['references']:
            test = tests[ref['test']]; g = f['tests'][f"test_{ref['test']:04}"]
            t, i, v = [g[k][:].astype(float) for k in ('test_time', 'current', 'voltage')]
            for number, repeat in enumerate(test['capacity_repeats']):
                if number not in repeats:continue
                first = int(np.searchsorted(t, repeat['start_s'])); last = int(np.searchsorted(t, repeat['end_s']))
                if t[first] != repeat['start_s'] or t[last] != repeat['end_s']: raise ValueError('Endpoint mismatch')
                start = first
                while start > 0 and abs(i[start-1]) < .01: start -= 1
                end = last+1
                while end < len(t) and abs(i[end]) < .01: end += 1
                if start == first or t[first]-t[start] < 1200 or t[end-1]-t[last] < 1200:
                    if boundary_refusals is None:raise ValueError('Missing declared rest boundary')
                    boundary_refusals.append(dict(test=ref['test'],repeat=number,reason='Missing declared rest boundary'))
                    continue
                current = float(np.median(i[first:last+1]))
                duration = float(t[last]-t[first]); rel = t[first:end]-t[first]
                # Keep source rows. Denser endpoint and logarithmic rest sampling;
                # the data clock and measured values are not shifted/scaled.
                desired = np.r_[np.linspace(0., duration, 160), duration-np.geomspace(.1, min(100., duration), 35),
                                duration+np.geomspace(.2, min(1800., rel[-1]-duration), 100)]
                ids = np.unique(np.minimum(np.searchsorted(rel, desired), len(rel)-1))
                times = rel[ids]; values = v[first:end][ids]
                loaded = times <= duration; rest = ~loaded
                max_delta = float(np.max(abs(i[first:last+1]-current)))
                rows.append(dict(cell=cell, protocol=protocol, test=ref['test'], repeat=number,
                    day=ref['absolute_day']-data['references'][0]['absolute_day'],
                    capacity_ah=repeat['capacity_ah'], duration_s=duration, current_a=current,
                    initial_v=float(v[first-1]), preceding_rest_s=float(t[first]-t[start]),
                    time=times, voltage=values, loaded=loaded, rest=rest,
                    full_time=rel,full_current=i[first:end],selected=ids,
                    source=str(path), source_sha256=data['source_sha256'],
                    metadata_sha256=digest(metadata), max_current_delta_a=max_delta,
                    cc_charge_error_ah=float(-current*duration/3600-repeat['capacity_ah'])))
                if temperature_history:
                    rows[-1]['full_temperature']=g['temperature'][first:end].astype(float)
                    rows[-1]['full_voltage']=v[first:end]
                if boundary_history:
                    rows[-1]['boundary_time']=t[start:first]-t[start]
                    rows[-1]['boundary_current']=i[start:first]
                    rows[-1]['boundary_voltage']=v[start:first]
                    rows[-1]['boundary_temperature']=g['temperature'][start:first].astype(float)
                    rows[-1]['boundary_gap_s']=float(t[first]-t[first-1])
    return rows
