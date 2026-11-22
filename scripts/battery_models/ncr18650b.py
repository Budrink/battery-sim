"""Verified whole-cell NCR18650B source adapter; no final targets in fitting.

Reference capacity is the SECOND full ~1C discharge to 2.5 V in RTP25.
Both repeats and measured temperatures remain in the audit. Calendar-series
histories include their repeated characterization, not pure isolated storage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from .sources import digest, save

MODEL = 'panasonic-ncr18650b'
CONDITIONS = {
    'L03': dict(temperature_c=40., soc_mean=.25, soc_swing=.025, kind='cycling'),
    'C06': dict(temperature_c=40., soc_mean=.95, soc_swing=.0001, kind='calendar_with_characterization'),
    'L201': dict(temperature_c=0., soc_mean=.15, soc_swing=0., kind='calendar_with_characterization'),
    'L202': dict(temperature_c=45., soc_mean=.15, soc_swing=0., kind='calendar_with_characterization'),
    'L203': dict(temperature_c=0., soc_mean=.55, soc_swing=0., kind='calendar_with_characterization'),
    'L204': dict(temperature_c=30., soc_mean=.55, soc_swing=0., kind='calendar_with_characterization'),
    'L205': dict(temperature_c=20., soc_mean=.95, soc_swing=0., kind='calendar_with_characterization'),
    'L206': dict(temperature_c=45., soc_mean=.95, soc_swing=0., kind='calendar_with_characterization'),
}

# Galijatovic et al. source paper, Table 2. Cell IDs in that table contain
# transcription conflicts; identify a protocol ONLY by the verified HDF info.
# Current labels are nominal C-rates, not inferred instantaneous measurements.
for _code, _values in {
    'L35': (40.,.2,2.,3.,.5,.55,.80),
    'L26': (40.,.2,.2,.2,.0003,.55,.80),
    'L06': (20.,.5,.2,.2,.0003,.25,.025),
    'L208': (0.,.05,1.5,1.5,0.,.55,.025),
    'L211': (0.,.05,1.5,1.5,0.,.40,.50),
    'L213': (30.,.05,1.5,1.5,0.,.70,.50),
    'L214': (45.,.05,1.5,1.5,0.,.70,.50),
    'L217': (20.,.5,1.5,1.5,0.,.25,.025),
    'L224': (20.,.5,1.5,1.5,0.,.55,.80),
    'L09': (5.,.2,1.,3.,.2,.80,.025),
    'L21': (5.,.2,.2,.2,.0003,.80,.15),
    'L207': (20.,.05,.9,1.5,.25,.25,.025),
    'L209': (45.,.05,.9,1.5,.25,.55,.025),
    'L210': (0.,.05,.9,1.5,.25,.85,.20),
    'L212': (20.,.05,.75,1.5,.25,.40,.50),
    'L215': (0.,.05,.3,1.5,.25,.55,.80),
    'L216': (45.,.05,.3,1.5,.25,.55,.80),
    'L218': (45.,.5,.75,1.5,.25,.25,.025),
    'L219': (45.,.5,.3,1.5,.25,.55,.025),
    'L220': (20.,.5,.75,1.5,.25,.85,.025),
    'L221': (45.,.5,1.5,1.5,0.,.85,.025),
    'L222': (45.,.5,1.5,1.5,0.,.40,.50),
    'L223': (20.,.5,.3,1.5,.25,.70,.50),
    'L225': (45.,.5,.75,1.5,.25,.55,.80),
    'V206': (20.,.2,1.,1.4,.03,.25,.15),
}.items():
    _t,_cc,_adc,_pdc,_freq,_soc,_swing=_values
    CONDITIONS[_code]=dict(temperature_c=_t,soc_mean=_soc,soc_swing=_swing,kind='cycling',
        nominal_charge_c_rate=_cc,nominal_average_discharge_c_rate=_adc,
        nominal_peak_discharge_c_rate=_pdc,discharge_pulse_frequency_hz=_freq,
        condition_source='Publisher article Table2; actual HDF expname/schedule verified before using mapping')

# Temperature-sequence protocols are distinct empirical scopes. Their fits
# must never be presented as a single-temperature constitutive material law.
for _code,_temps,_cc,_adc,_pdc,_freq,_soc,_swing in (
    ('V209',[0.,20.,45.],.05,.3,1.5,.25,.55,.025),
    ('V210',[20.,45.,0.],.25,.75,1.5,.25,.70,.20),
    ('V211',[45.,0.,20.],.25,1.5,1.5,0.,.55,.80)):
    CONDITIONS[_code]=dict(kind='cycling_sequence',published_temperature_sequence_c=_temps,
        nominal_charge_c_rate=_cc,nominal_average_discharge_c_rate=_adc,nominal_peak_discharge_c_rate=_pdc,
        discharge_pulse_frequency_hz=_freq,soc_mean=_soc,soc_swing=_swing,
        condition_source='Publisher Table2; sequence-specific capacity only, not a constant-temperature law')


class Source:
    def __init__(self, root, policy_path):
        self.root = root
        self.policy_path = policy_path
        self.policy = json.loads(policy_path.read_text())
        if self.policy['model_id'] != MODEL:
            raise ValueError('Wrong cell model')
        self.rows = {r['physical_cell']:r for r in self.policy['files']}
        self.manifest = json.loads((root/'source-manifest.json').read_text())
        self.files = {r['path']:r for r in self.manifest['files']}

    def checked(self, cell):
        row = self.rows[cell]
        if row['role'] == 'final_validation':
            raise ValueError('Final physical cell is sealed: '+cell)
        record = self.files[row['path']]
        path = self.root/row['path']
        if record['status'] != 'verified' or record['checksum'] != 'md5:'+row['publisher_md5']:
            raise ValueError('Unverified source')
        if path.stat().st_size != row['bytes'] or digest(path) != record['sha256']:
            raise ValueError('Source changed after acquisition')
        return path


def phases(step):
    edges = np.r_[0,np.flatnonzero(np.diff(step)!=0)+1,len(step)]
    return [(int(a),int(b)) for a,b in zip(edges[:-1],edges[1:])]


def capacity_repeats(data):
    t,i,v,q,temp,step = (data[k] for k in ('test_time','current','voltage','dischargecap','temperature','stepindex'))
    if len({len(x) for x in (t,i,v,q,temp,step)}) != 1 or np.any(np.diff(t)<0):
        raise ValueError('Mismatched arrays or backwards clock')
    result = []
    for a,b in phases(step):
        if b-a<2 or t[b-1]-t[a]<500:
            continue
        current = float(np.median(i[a:b]))
        starts_full = v[a]>3.8 or (a>0 and v[a-1]>4.1 and abs(i[a-1])<.01)
        if not (-3.7<current<-2.9 and starts_full and 2.45<v[b-1]<2.55):
            continue
        if not all(np.isfinite(x[a:b]).all() for x in (t,i,v,q,temp)):
            raise ValueError('Invalid full capacity discharge')
        # Counters restart at steps. Include any small first logged charge;
        # never subtract the previous step's unrelated cumulative discharge.
        if q[a]>.02:
            raise ValueError('Capacity phase does not start at reset counter')
        capacity = float(q[b-1])
        integral = float(-np.trapz(i[a:b],t[a:b])/3600)
        result.append(dict(step=int(step[a]),start_s=float(t[a]),end_s=float(t[b-1]),
            capacity_ah=capacity,current_integral_ah=integral,
            charge_discrepancy_ah=integral-capacity,mean_current_a=current,
            temperature_median_c=float(np.median(temp[a:b])),
            temperature_range_c=[float(np.min(temp[a:b])),float(np.max(temp[a:b]))],
            voltage_range_v=[float(v[a]),float(v[b-1])],rows=b-a))
    return result


def counter_throughput(counter):
    """Sum positive per-step charge increments; retain reset/noise diagnostics."""
    q = np.asarray(counter,dtype=float)
    if not np.isfinite(q).all() or np.any(q<0):
        raise ValueError('Invalid unsigned charge counter')
    dq = np.diff(q,prepend=0.)
    resets = dq < -1e-5
    increments = np.where(resets,q,np.maximum(dq,0.))
    return np.cumsum(increments), int(resets.sum()), float(-dq[(dq<0)&~resets].sum())


def extract(source, cell, *, initial_reference_boundary=False, observed_history_only=False):
    path = source.checked(cell)
    return _extract_verified_path(path, cell, source.rows[cell]['role'],
        initial_reference_boundary=initial_reference_boundary, observed_history_only=observed_history_only)


def _extract_verified_path(path, cell, role, *, initial_reference_boundary=False, observed_history_only=False):
    """Decoder for checked sources; final access requires a frozen plan receipt.

    Calibration must use extract(Source, cell), whose gate runs before opening.
    """
    references, summaries = [], []
    unqualified_prefix=[]
    positive = negative = 0.
    with h5py.File(path,'r') as f:
        info = sorted(f['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest'])))
        protocols = sorted({r['expname'].decode() for r in info if not r['expname'].startswith(b'RTP') and r['expname']!=b'SetSoC'})
        if (not protocols or (not observed_history_only
                and (len(protocols)!=1 or any(p not in CONDITIONS for p in protocols)))):
            raise ValueError('Unmapped/ambiguous source protocol: '+str(protocols))
        protocol = protocols[0] if len(protocols)==1 else 'mixed:'+'+'.join(protocols)
        # Frozen replay consumes measured charge/voltage/time, not nominal
        # protocol settings. Preserve unknown labels explicitly; do not infer
        # chamber conditions or permit these records in nominal-condition fits.
        condition = CONDITIONS[protocols[0]] if len(protocols)==1 and protocol in CONDITIONS else dict(
            kind='observed_history_only', protocols={p:CONDITIONS.get(p) for p in protocols},
            nominal_conditions_qualified=all(p in CONDITIONS for p in protocols),
            scope='Original chronological load history only; no single nominal condition or per-protocol fit')
        previous_end = None
        for row in info:
            ident = int(row['idtest']); label=row['expname'].decode()
            g = f['tests'][f'test_{ident:04}']
            t = g['test_time'][:]
            reversals=np.flatnonzero(np.diff(t)<0)
            max_reverse=float(np.max(-np.diff(t)[reversals])) if len(reversals) else 0.
            if not np.isfinite(t).all() or max_reverse>.1:
                if initial_reference_boundary and not references and label!='RTP25':
                    # Capacity aging starts at the first measured RTP25 C0.
                    # Unknown exposure BEFORE that boundary cancels out of all
                    # later relative throughput and is not part of this replay.
                    # Never shift/sort the faulty source time or omit a fault
                    # inside the scored history. No thermal-prefix claim.
                    unqualified_prefix.append(dict(test=ident,label=label,
                        reason='Invalid physical time before initial capacity reference',
                        max_clock_reverse_s=max_reverse,source_rows=len(t)))
                    continue
                raise ValueError('Invalid physical time')
            qp,resets,noise = counter_throughput(g['chargecap'][:])
            qn,_,_ = counter_throughput(g['dischargecap'][:])
            start = float(row['startdatetime'])
            summary = dict(test=ident,label=label,start_day=start,end_day=start+float(t[-1])/86400,
                positive_charge_ah=float(qp[-1]),discharged_charge_ah=float(qn[-1]),
                charge_counter_resets=resets,negative_counter_roundoff_ah=noise,
                source_clock_reversals=len(reversals),max_clock_reverse_s=max_reverse,
                overlap_previous_s=0. if previous_end is None else max(0.,(previous_end-start)*86400))
            # Dates are Excel-style serial days rounded to 0.01 day. Do not
            # shift test histories to force exact adjacency or erase overlap.
            previous_end=summary['end_day']
            if label.startswith('RTP'):
                data={k:g[k][:] for k in ('test_time','current','voltage','dischargecap','temperature','stepindex')}
                try:
                    repeats=capacity_repeats(data)
                except ValueError as error:
                    if not observed_history_only or label=='RTP25':
                        raise
                    # The frozen capacity target is RTP25 only. A failure to
                    # decode another temperature's capacity must not erase its
                    # measured load or block an otherwise qualified history.
                    # The source-clock/load checks above still apply unchanged.
                    repeats=[]
                    summary['excluded_capacity_reason']=str(error)
                    summary['unscored_reference_load_retained']=True
                summary['capacity_repeats']=repeats
                if label=='RTP25' and len(repeats)==2:
                    selected=repeats[1]
                    end_index=int(np.searchsorted(t,selected['end_s']))
                    references.append(dict(test=ident,absolute_day=start+selected['end_s']/86400,
                        capacity_ah=selected['capacity_ah'],temperature_median_c=selected['temperature_median_c'],
                        positive_charge_ah=positive+float(qp[end_index]),
                        discharged_charge_ah=negative+float(qn[end_index]),
                        repeat_difference_ah=repeats[0]['capacity_ah']-selected['capacity_ah']))
                elif label=='RTP25':
                    summary['excluded_capacity_reason']='Require exactly two complete full discharges; no partial inferred capacity'
            summaries.append(summary)
            positive+=float(qp[-1]);negative+=float(qn[-1])
    if len(references)<5:
        raise ValueError('Insufficient complete RTP25 references')
    t0=references[0]['absolute_day'];q0=references[0]['positive_charge_ah']
    for r in references:
        r.update(days=r['absolute_day']-t0,positive_nominal_charges=(r['positive_charge_ah']-q0)/3.25)
    return dict(id=cell,split=role,model_id=MODEL,source=str(path),source_sha256=digest(path),
        protocol=protocol,condition=condition,references=references,tests=summaries,
        unqualified_pre_reference_tests=unqualified_prefix,
        source_time='Original serial days plus test_time/86400; initial reference defines elapsed age only',
        measurement='Second complete ~1C discharge to 2.5 V in each RTP25; all repeats retained',
        limitations=['Protocol calendar age includes repeated characterization and unlogged storage intervals',
                    'Measured discharge temperature includes Joule self-heating; not the chamber setpoint',
                    'Raw start dates rounded to 0.01 day; chronology not shifted to remove overlaps'])


def prepare(root, policy, output, cells, *, initial_reference_boundary=False):
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    source=Source(root,policy)
    manifest=[]
    for cell in cells:
        result=extract(source,cell,initial_reference_boundary=initial_reference_boundary)
        save(output/(cell+'.json'),result)
        refs=result['references']
        manifest.append(dict(id=cell,protocol=result['protocol'],split=result['split'],references=len(refs),
            derived_sha256=digest(output/(cell+'.json')),
            days=refs[-1]['days'],initial_ah=refs[0]['capacity_ah'],last_ah=refs[-1]['capacity_ah']))
        print(manifest[-1],flush=True)
    save(output/'manifest.json',dict(model_id=MODEL,source=str(root),split_policy=str(policy),
        split_policy_sha256=digest(policy),source_manifest_sha256=digest(root/'source-manifest.json'),
        code_sha256=digest(Path(__file__)),cases=manifest))
    (output/'source.py').write_text(Path(__file__).read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','policy','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('cells',nargs='+')
    parser.add_argument('--initial-reference-boundary',action='store_true',help='Disclose invalid non-RTP25 prehistory; start capacity aging at first measured reference only')
    args=parser.parse_args();prepare(args.source,args.policy,args.output,args.cells,initial_reference_boundary=args.initial_reference_boundary)
