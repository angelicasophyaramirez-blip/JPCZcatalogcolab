"""Freeze saved cases and plan exact operational GEFS/WN2 comparisons.

This module reads only small saved tables. It never opens a weather archive.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

COMPARISON_DAYS = (1, 3, 5, 6, 7, 8, 9, 10)
CASE_COLUMNS = ('event_number', 'review_key', 'event_start_utc', 'event_end_utc',
                'event_peak_utc', 'valid_time_utc', 'vortex_classification')


def utc_string(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError('A comparison timestamp is missing.')
    stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
    return stamp.isoformat().replace('+00:00', 'Z')


def atomic_csv(frame, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def freeze_comparison_cases(sources, destination):
    """Freeze the intersection of complete saved field cohorts, never catalog row numbers.

    Adding a lead must not silently replace the previously reviewed cohort. An
    existing freeze is immutable; use a new destination for a different study.
    """
    frames = []
    for source in sources:
        path = Path(source) / 'case_ranks.csv'
        frame = pd.read_csv(path, float_precision='round_trip')
        required = {*CASE_COLUMNS, 'in_common_sample', 'member_count'}
        if required - set(frame):
            raise ValueError(f'Missing saved case metadata in {path}: {required-set(frame)}')
        frame = frame.loc[frame.in_common_sample.astype(str).str.lower().eq('true')].copy()
        if frame.empty or not frame.member_count.eq(64).all():
            raise ValueError(f'Freeze requires complete 64-member WN2 cases: {path}')
        cases = frame[list(CASE_COLUMNS)].drop_duplicates()
        if cases.review_key.duplicated().any():
            raise ValueError('Saved case has conflicting times or categories.')
        for column in ('event_start_utc', 'event_end_utc', 'event_peak_utc', 'valid_time_utc'):
            cases[column] = cases[column].map(utc_string)
        frames.append(cases)
    if not frames:
        raise ValueError('Choose saved field result folders first.')
    common = set.intersection(*(set(frame.review_key) for frame in frames))
    if not common:
        raise ValueError('No complete cases shared by the selected fields.')
    result = frames[0].loc[frames[0].review_key.isin(common)].sort_values('valid_time_utc').reset_index(drop=True)
    for frame in frames[1:]:
        other = frame.set_index('review_key').loc[result.review_key].reset_index()
        if not result[list(CASE_COLUMNS)].equals(other[list(CASE_COLUMNS)]):
            raise ValueError('Fields disagree on event identity, timing or vortex classification.')
    if result.event_number.duplicated().any():
        raise ValueError('Event numbers are ambiguous; review the saved catalog identities.')
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'frozen_cases.csv'
    if path.exists():
        previous = pd.read_csv(path)
        if not previous.equals(result):
            raise ValueError('Frozen comparison cohort differs. Use a new comparison folder; existing study retained.')
    else:
        atomic_csv(result, path)
    digest = hashlib.sha256(result.to_json(orient='records').encode()).hexdigest()
    definition = dict(case_count=len(result), signature=digest, sources=[str(Path(s)) for s in sources],
        target_rule='exact saved Notebook 37 valid_time_utc; current study is onset-aligned',
        selected_cases='intersection of the saved complete field cohorts',
        reference='historical JPCZ-event climatology, 229 targets in the current study; not all winter weather',
        original_results_modified=False)
    (destination / 'cohort_definition.json').write_text(json.dumps(definition, indent=2))
    return result


def select_frozen_catalog(catalog, frozen_path):
    """Select current catalog rows by frozen event identity and reject timing drift."""
    frozen = pd.read_csv(frozen_path)
    if frozen.review_key.duplicated().any() or catalog.review_key.duplicated().any():
        raise ValueError('Duplicate case identity.')
    indexed = catalog.set_index('review_key', drop=False)
    if set(frozen.review_key) - set(indexed.index):
        raise ValueError('Frozen cases missing from current catalog; inspect revised events before rerunning.')
    chosen = indexed.loc[frozen.review_key].reset_index(drop=True).copy()
    if chosen.target_valid_time.map(utc_string).tolist() != frozen.valid_time_utc.map(utc_string).tolist():
        raise ValueError('Current timing differs from frozen WN2 verification targets.')
    if 'vortex_classification' in chosen:
        if chosen.vortex_classification.tolist() != frozen.vortex_classification.tolist():
            raise ValueError('Vortex labels changed since the saved comparison; reconcile classifications first.')
    return chosen


def comparison_schedule(cases, days=COMPARISON_DAYS, *, all_cycles=True):
    """One fixed saved valid time; four initialization cycles have different exact leads."""
    if not days or any(isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= 15 for d in days):
        raise ValueError('Nominal lead days must be integers from 1 to 15.')
    if list(days) != sorted(set(days)):
        raise ValueError('Nominal lead days must be distinct and increasing.')
    rows = []
    for case in cases.to_dict('records'):
        valid = pd.Timestamp(utc_string(case['valid_time_utc']))
        if valid.hour not in (0, 6, 12, 18) or valid.minute or valid.second or valid.microsecond or valid.nanosecond:
            raise ValueError('Saved valid time must be an exact 00/06/12/18 UTC timestamp.')
        for day in days:
            matched = valid - pd.Timedelta(days=day)
            initializations = [matched.normalize()+pd.Timedelta(hours=h) for h in (0, 6, 12, 18)] if all_cycles else [matched]
            for init in initializations:
                lead = int((valid-init).total_seconds()/3600)
                if not 0 <= lead <= 384 or lead % 6:
                    raise ValueError('Exact GEFS forecast hour is outside the supported schedule.')
                rows.append({**case, 'nominal_lead_days': day, 'init_time_utc': utc_string(init),
                    'valid_time_utc': utc_string(valid), 'lead_hours': lead, 'lead_days': lead/24,
                    'cycle_utc': init.strftime('%H'), 'matched_original_timing': init == matched,
                    'forecast_hour_file_label': f'f{lead:03d}'})
    result = pd.DataFrame(rows)
    if result.duplicated(['review_key', 'init_time_utc', 'valid_time_utc']).any():
        raise ValueError('The cycle extension generated duplicate forecast requests.')
    return result


def saved_input_coverage(schedule, field_sources, *, expected_members=64, supplemental_members=None):
    """Audit exact member and ERA5 rows; a different initialization never fills a gap."""
    rows = []
    supplement=pd.DataFrame()
    if supplemental_members is not None and Path(supplemental_members).is_file():
        try:supplement=pd.read_csv(supplemental_members,dtype={'member':str},float_precision='round_trip')
        except pd.errors.EmptyDataError:pass
    for field, source in field_sources.items():
        source = Path(source)
        def read(name):
            path = source / name
            if not path.is_file(): return pd.DataFrame()
            try: return pd.read_csv(path, dtype={'member': str}, float_precision='round_trip')
            except pd.errors.EmptyDataError: return pd.DataFrame()
        members, reference = read('member_values.csv'), read('era5_reference.csv')
        if not supplement.empty:
            extra=supplement.loc[supplement.field_id.eq(field)].copy()
            keys=['review_key','init_time_utc','valid_time_utc','lead_hours','polygon','member']
            if not extra.empty:
                if not members.empty:
                    existing=pd.MultiIndex.from_frame(members[keys])
                    extra=extra.loc[~pd.MultiIndex.from_frame(extra[keys]).isin(existing)]
                members=pd.concat([members,extra],ignore_index=True)
        for frame in (members, reference):
            for name in ('init_time_utc', 'valid_time_utc'):
                if name in frame: frame[name] = frame[name].map(utc_string)
        for request in schedule.to_dict('records'):
            selected = members
            for name in ('review_key', 'init_time_utc', 'valid_time_utc', 'lead_hours'):
                selected = selected.loc[selected[name].eq(request[name])] if name in selected else selected.iloc[:0]
            complete_regions = []
            for region in ('JPCZ polygon', 'Coastal wedge'):
                group = selected.loc[selected.polygon.eq(region)] if 'polygon' in selected else selected.iloc[:0]
                value_column = 'value' if 'value' in group else 'divergence_1e5_s-1'
                finite = (pd.to_numeric(group[value_column], errors='coerce').map(
                    lambda x: pd.notna(x) and abs(x) != float('inf')).all() if value_column in group else False)
                if len(group)==expected_members and group.member.nunique()==expected_members and finite:
                    complete_regions.append(region)
            ref = reference
            for name in ('review_key', 'valid_time_utc'):
                ref = ref.loc[ref[name].eq(request[name])] if name in ref else ref.iloc[:0]
            reference_ok = (len(ref)==2 and 'polygon' in ref and
                            set(ref.polygon)=={'JPCZ polygon', 'Coastal wedge'})
            value_column='value' if 'value' in ref else 'divergence_1e5_s-1'
            reference_ok=reference_ok and value_column in ref and pd.to_numeric(
                ref[value_column],errors='coerce').map(lambda x:pd.notna(x) and abs(x)!=float('inf')).all()
            rows.append({**request, 'field_id': field, 'saved_wn2_regions':len(complete_regions),
                'wn2_status':'saved' if len(complete_regions)==2 else 'missing_or_incomplete',
                'era5_status':'saved' if reference_ok else 'missing_or_incomplete', 'source':str(source)})
    return pd.DataFrame(rows)


def resume_wn2_extension(coverage, archive, destination, field_specs, job_runner, *, max_requests=2, progress=print):
    """Retrieve exact extra cycles without overwriting original Notebook 37 exports.

    The existing worker checkpoints four-member groups immediately. These requests
    may have fractional-day leads; they must not masquerade as integer-day rows.
    """
    import numpy as np
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    attempted=0;statuses=[];values=[]
    for row in coverage.to_dict('records'):
        spec=field_specs[row['field_id']]
        identity=dict(field=row['field_id'],review_key=row['review_key'],init_time_utc=row['init_time_utc'],
            valid_time_utc=row['valid_time_utc'],lead_hours=int(row['lead_hours']),
            archive_root=archive.root,overrides=archive.overrides,
            diagnostic='Notebook 37 native-grid spherical diagnostic; unchanged',spec=spec.__dict__)
        identity=json.loads(json.dumps(identity,sort_keys=True))
        signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
        folder=destination/row['field_id']/signature;marker=folder/'complete.json';data=None
        if row['wn2_status']=='saved' and not marker.exists():
            statuses.append({**row,'status':'saved_original','detail':'Exact original member rows already exist.'});continue
        if marker.exists():
            try:
                saved=json.loads(marker.read_text())
                if saved['identity']==identity:data=saved['data']
            except (OSError,ValueError,KeyError):pass
        def checked(data):
            return (data is not None and len(data.get('members',[]))==64 and len(set(data['members']))==64
                and data.get('init_time')==row['init_time_utc'] and data.get('valid_time')==row['valid_time_utc']
                and data.get('lead_hours')==int(row['lead_hours'])
                and set(data.get('values',{}))=={'JPCZ polygon','Coastal wedge'}
                and all(len(x)==64 and np.isfinite(x).all() for x in data['values'].values()))
        if not checked(data):data=None
        if data is None and max_requests is not None and attempted>=max_requests:
            statuses.append({**row,'status':'not_attempted','detail':'Pass limit reached.'});continue
        if data is None:
            attempted+=1
            folder.mkdir(parents=True,exist_ok=True)
            request=dict(init_time=row['init_time_utc'],valid_time=row['valid_time_utc'],
                         lead_hours=int(row['lead_hours']),lead_days=float(row['lead_hours'])/24)
            try:
                data=job_runner('forecast',dict(request=request,spec=spec.__dict__,group_cache=str(folder/'groups')))
                if not checked(data):raise ValueError('Returned WN2 members or exact timing failed validation.')
                temporary=folder/'.complete.tmp.json'
                temporary.write_text(json.dumps(dict(identity=identity,data=data),allow_nan=False));temporary.replace(marker)
            except KeyboardInterrupt:
                atomic_csv(pd.DataFrame(statuses),destination/'status.csv');raise
            except Exception as error:
                statuses.append({**row,'status':'failed','detail':f'{type(error).__name__}: {error}'})
                atomic_csv(pd.DataFrame(statuses),destination/'status.csv');continue
        statuses.append({**row,'status':'saved_extension','detail':'Validated 64-member checkpoint.'})
        for region,regional in data['values'].items():
            values.extend({**row,'polygon':region,'member':str(member),'value':float(value),
                'field':spec.key,'pressure_hpa':spec.level,'units':spec.units,'source':'WN2'}
                for member,value in zip(data['members'],regional))
        progress(f"WN2 cycle extension | event {row['event_number']} | {row['field_id']} | {row['cycle_utc']}Z | {row['lead_hours']} h saved")
        atomic_csv(pd.DataFrame(statuses),destination/'status.csv')
    atomic_csv(pd.DataFrame(values),destination/'member_values.csv')
    status=pd.DataFrame(statuses);atomic_csv(status,destination/'status.csv');return status
