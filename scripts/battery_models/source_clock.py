"""Parse publisher calendar stamps without fitting a trajectory time offset."""
from datetime import datetime,timezone
from pathlib import Path
from scipy.io import loadmat


def parse_start(stamp,filename):
    # These exported MAT files mix D/M/Y and M/D/Y formats. The publisher's
    # M-D-Y filename supplies an independent calendar-date discriminator.
    declared=datetime.strptime(Path(filename).name[:8],'%m-%d-%y').date()
    stamp=' '.join(str(stamp).split());choices=set()
    for date in ('%m/%d/%Y','%d/%m/%Y'):
        for clock in ('%I:%M:%S %p','%I:%M:%S.%f %p','%H:%M:%S','%H:%M:%S.%f'):
            try:
                value=datetime.strptime(stamp,date+' '+clock)
                if value.date()==declared:choices.add(value.replace(tzinfo=timezone.utc).timestamp())
            except ValueError:pass
    if len(choices)!=1:raise ValueError('Ambiguous/inconsistent publisher calendar '+repr(stamp)+' / '+str(filename))
    return choices.pop()


def clock_start(path):
    raw=loadmat(path,simplify_cells=True)['meas']['TimeStamp']
    return parse_start(raw if isinstance(raw,str) else raw[0],path)
