"""Conservative repair of duplicated/local out-of-order original cycler rows.

Never alter a time or value. MSG/ERR are barriers. A reordered segment must
agree with independent wall-clock stamps; large clock resets are rejected.
"""
from datetime import datetime


def seconds(value):
    h, m, s = value.split(':')
    return int(h)*3600+int(m)*60+float(s)


def canonicalize(records):
    output, segment = [], []
    audit = dict(exact_duplicate_rows_removed=0, reordered_segments=0,
                 original_backward_intervals=0, backward_intervals_after_dedup=0, moved_rows=0)

    def flush():
        if not segment:
            return
        raw_times=[seconds(row['Prog Time']) for row in segment]
        audit['original_backward_intervals'] += sum(b<a for a,b in zip(raw_times,raw_times[1:]))
        unique, seen = [], set()
        for row in segment:
            key = tuple(sorted(row.items()))
            if key in seen:
                audit['exact_duplicate_rows_removed'] += 1
            else:
                unique.append(row)
                seen.add(key)
        times = [seconds(row['Prog Time']) for row in unique]
        backwards = [a-b for a,b in zip(times,times[1:]) if b<a]
        audit['backward_intervals_after_dedup'] += len(backwards)
        if backwards:
            if max(backwards)>3.1:
                raise ValueError('Large source clock reset; local ordering repair refused')
            ordered = sorted(unique,key=lambda row: seconds(row['Prog Time']))
            wall = [datetime.strptime(row['Time Stamp'], '%m/%d/%Y %I:%M:%S %p') for row in ordered]
            t = [seconds(row['Prog Time']) for row in ordered]
            for j in range(1,len(t)):
                dw = (wall[j]-wall[j-1]).total_seconds()
                if dw<0 or abs(dw-(t[j]-t[j-1]))>2.:
                    raise ValueError('Wall/program clocks disagree; ordering repair refused')
            audit['reordered_segments'] += 1
            audit['moved_rows'] += sum(a!=b for a,b in zip(unique,ordered))
            unique = ordered
        output.extend(unique)
        segment.clear()

    for row in records:
        if row['Status'] in ('MSG','ERR'):
            flush()
            output.append(row)
        else:
            segment.append(row)
    flush()
    return output,audit
