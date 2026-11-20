"""Immutable stage folders and shared HG2 progress monitor publication."""
from pathlib import Path
from .calibrate import atomic_json
from .thermal_series import digest


def begin(output,source,series,monitor=None):
    output.mkdir(parents=True,exist_ok=False)
    source=Path(source);(output/source.name).write_text(source.read_text())
    atomic_json(output/'provenance.json',dict(series=str(series),series_sha256=digest(series),
                source_sha256=digest(source),status='development candidate, not native promotion'))
    if monitor:monitor.mkdir(parents=True,exist_ok=True)


def publish(output,state,monitor=None):
    atomic_json(output/'status.json',state)
    if monitor:atomic_json(monitor/'status.json',state)


def state(output,stage,model):
    return dict(run=output.name,status='running',stage=stage,model=model,cases=[],evaluations=0,
                holdout='Whole cells/conditions withheld; development checks, not external validation')
