"""Paired native-grid GEFS/WN2 skill from saved scalars; no weather retrieval.

The ERA5 truth and historical reference stay identical to Notebook 37. GEFS
uses its published 0.5-degree winds/height; WN2 retains its original calculation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS=('JPCZ polygon','Coastal wedge')
GROUPS=('All','Vortex','Non-vortex')
MODELS=('WN2','GEFS')
COLORS={'WN2':'#087f8c','GEFS':'#b75b23'}
FIELD_TITLES={'divergence_925hpa':'925-hPa horizontal divergence','height_500hpa':'500-hPa geopotential height'}
KEYS=['review_key','polygon','init_time_utc','valid_time_utc','lead_hours']


def read_table(path):
    path=Path(path)
    if not path.is_file():return pd.DataFrame()
    try:return pd.read_csv(path,dtype={'member':str},float_precision='round_trip')
    except pd.errors.EmptyDataError:return pd.DataFrame()


def canonical_time(value):
    time=pd.Timestamp(value)
    if pd.isna(time):raise ValueError('Missing model-comparison time.')
    time=time.tz_localize('UTC') if time.tzinfo is None else time.tz_convert('UTC')
    return time.isoformat().replace('+00:00','Z')


def crps_scores(values,observation):
    values=np.sort(np.asarray(values,dtype=float));m=len(values);y=float(observation)
    if m<2 or not np.isfinite(values).all() or not np.isfinite(y):raise ValueError('Finite ensemble and ERA5 values required.')
    half_pair_sum=float(np.dot(2*np.arange(1,m+1)-m-1,values))
    absolute=float(np.mean(np.abs(values-y)))
    return absolute-half_pair_sum/m**2,absolute-half_pair_sum/(m*(m-1))


def percentile_rank_weights(values,observation,case_key):
    """Five equal rank-percentile groups, with fractional boundary allocation.

    GEFS has 31 possible verifying ranks; WN2 has 65. A rank represents a
    1/(M+1) interval. Distributing overlap into quintiles gives exactly 20%
    nominal expectation for both sizes, rather than pretending 31 divides by 5.
    """
    x=np.asarray(values,dtype=float);y=float(observation)
    lower=int((x<y).sum())+1;upper=lower+int((x==y).sum())
    seed=int.from_bytes(hashlib.sha256(('37|'+case_key).encode()).digest()[:8],'big')
    rank=int(np.random.default_rng(seed).integers(lower,upper+1)) if upper>lower else lower
    a,b=(rank-1)/(len(x)+1),rank/(len(x)+1)
    edges=np.linspace(0,1,6)
    weights=np.maximum(0,np.minimum(b,edges[1:])-np.maximum(a,edges[:-1]))/(b-a)
    weights/=weights.sum()
    return rank,weights


def _normalize(frame):
    result=frame.copy()
    for name in ('valid_time_utc','init_time_utc'):
        if name in result:result[name]=result[name].map(canonical_time)
    if 'member' in result:result['member']=result.member.astype(str)
    if 'value' not in result and 'divergence_1e5_s-1' in result:result['value']=result['divergence_1e5_s-1']
    return result


def _groups(frame):
    yield 'All',frame
    for category in ('Vortex','Non-vortex'):
        yield category,frame.loc[frame.vortex_classification.eq(category)]


def build_paired_scores(schedule,gefs_values,field_sources,*,wn2_extension=None):
    """Return exact paired case scores and an explicit missing-input audit.

    Primary common cohorts require both regions and EVERY configured matched
    lead in each field. Four-cycle rows are exported separately and never pooled.
    """
    gefs_values=_normalize(gefs_values)
    extension=_normalize(read_table(wn2_extension)) if wn2_extension else pd.DataFrame()
    rows=[];audit=[]
    for field_id,source in field_sources.items():
        source=Path(source);wn2=_normalize(read_table(source/'member_values.csv'))
        reference=_normalize(read_table(source/'crpss/crpss_cases.csv'))
        if not extension.empty:
            extra=extension.loc[extension.field_id.eq(field_id)]
            if not extra.empty:
                if not wn2.empty:
                    keys=KEYS+['member']
                    extra=extra.loc[~pd.MultiIndex.from_frame(extra[keys]).isin(pd.MultiIndex.from_frame(wn2[keys]))]
                wn2=pd.concat([wn2,extra],ignore_index=True)
        model_frames={'WN2':wn2,'GEFS':gefs_values.loc[gefs_values.field_id.eq(field_id)] if not gefs_values.empty else pd.DataFrame()}
        # Group small scalar indexes once, instead of rescanning the full member table per job.
        lookups={model:{key:part for key,part in frame.groupby(KEYS,sort=False)} if not frame.empty else {}
                 for model,frame in model_frames.items()}
        refs={}
        if not reference.empty:
            for key,part in reference.groupby(['review_key','polygon','valid_time_utc'],sort=False):
                for name in ('era5_value','reference_crps'):
                    if name not in part or not np.isfinite(part[name]).all() or not np.allclose(part[name],part[name].iloc[0],rtol=1e-12,atol=1e-12):
                        raise ValueError('Saved reference/ERA5 values disagree across leads.')
                if part.reference_crps.iloc[0]<0:raise ValueError('Reference CRPS must be nonnegative.')
                refs[key]=part.iloc[0]
        for request in schedule.to_dict('records'):
            request={**request,'init_time_utc':canonical_time(request['init_time_utc']),
                     'valid_time_utc':canonical_time(request['valid_time_utc'])}
            for region in REGIONS:
                ref=refs.get((request['review_key'],region,request['valid_time_utc']))
                reason=[];selected={}
                for model,expected in (('WN2',64),('GEFS',30)):
                    key=(request['review_key'],region,request['init_time_utc'],request['valid_time_utc'],request['lead_hours'])
                    part=lookups[model].get(key,pd.DataFrame())
                    if model=='GEFS' and not part.empty:part=part.loc[part.member.ne('gec00')]
                    if (len(part)!=expected or part.member.nunique()!=expected or not np.isfinite(part.value).all()) if not part.empty else True:
                        reason.append(f'{model}: needs {expected} distinct finite members')
                        continue
                    if model=='GEFS':
                        if set(part.member)!={f'gep{i:02d}' for i in range(1,31)}:raise ValueError('GEFS perturbed member identities differ.')
                        if not part.grid_resolution_degrees.eq(.5).all():raise ValueError('This approved comparison requires GEFS 0.5-degree output.')
                    init=pd.to_datetime(part.init_time_utc,utc=True);valid=pd.to_datetime(part.valid_time_utc,utc=True)
                    if not (init+pd.to_timedelta(part.lead_hours,unit='h')).eq(valid).all():raise ValueError('Model initialization plus lead differs from valid time.')
                    selected[model]=part
                if ref is None:reason.append('ERA5 or matched historical-reference score missing; finish Notebook 37/5d')
                if reason:
                    audit.append({**request,'field_id':field_id,'polygon':region,'status':'pending','detail':'; '.join(reason)})
                    continue
                for model,part in selected.items():
                    if 'units' in part and not part.units.eq(ref.units).all():raise ValueError('Model/reference units differ.')
                    raw,fair=crps_scores(part.value,float(ref.era5_value))
                    rank,weights=percentile_rank_weights(part.value,float(ref.era5_value),f"{request['review_key']}|{request['lead_hours']}|{region}")
                    rows.append({**request,'field_id':field_id,'field':ref.field,'pressure_hpa':int(ref.pressure_hpa),
                        'units':ref.units,'polygon':region,'model':model,'member_count':len(part),
                        'era5_value':float(ref.era5_value),'reference_crps':float(ref.reference_crps),
                        'crps':raw,'fair_crps':fair,'reference_targets':int(ref.reference_targets),
                        'reference_kind':ref.reference_kind,'era5_rank':rank,
                        'forecast_mean':float(part.value.mean()),'signed_mean_error':float(part.value.mean()-ref.era5_value),
                        'below_member_min':bool(ref.era5_value<part.value.min()),
                        'above_member_max':bool(ref.era5_value>part.value.max()),
                        'gefs_grid_degrees':.5,'spatial_policy':'native grids; unchanged ERA5 truth and historical reference',
                        **{f'rank_group_{i+1}_weight':float(w) for i,w in enumerate(weights)}})
                audit.append({**request,'field_id':field_id,'polygon':region,'status':'paired','detail':'exact timing; both complete ensembles; same ERA5/reference'})
    scores=pd.DataFrame(rows)
    if not scores.empty:
        scores['in_primary_common_sample']=False
        primary=schedule.loc[schedule.matched_original_timing]
        expected={(key,region,int(lead)) for key in ('WN2','GEFS') for region in REGIONS for lead in primary.lead_hours.unique()}
        for field_id,field in scores.loc[scores.matched_original_timing].groupby('field_id'):
            common=[key for key,part in field.groupby('review_key')
                if not part.duplicated(['model','polygon','lead_hours']).any()
                and set(zip(part.model,part.polygon,part.lead_hours))==expected]
            scores.loc[scores.field_id.eq(field_id)&scores.review_key.isin(common)&scores.matched_original_timing,'in_primary_common_sample']=True
    return scores,pd.DataFrame(audit)


def summarize_paired(scores):
    rows=[];ranks=[]
    if scores.empty:return pd.DataFrame(),pd.DataFrame()
    primary=scores.loc[scores.in_primary_common_sample]
    for (field,region,lead,model),part in primary.groupby(['field_id','polygon','lead_hours','model'],sort=False):
        for group,frame in _groups(part):
            if frame.empty:continue
            error=float(frame.crps.mean());reference=float(frame.reference_crps.mean())
            rows.append(dict(field_id=field,polygon=region,lead_hours=lead,lead_days=lead/24,model=model,
                event_group=group,cases=frame.review_key.nunique(),member_count=int(frame.member_count.iloc[0]),
                mean_crps=error,mean_fair_crps=float(frame.fair_crps.mean()),mean_reference_crps=reference,
                crpss_percent=100*(1-error/reference) if reference>0 else np.nan,
                mean_signed_error=float(frame.signed_mean_error.mean()),units=frame.units.iloc[0]))
            for i in range(5):
                mass=float(frame[f'rank_group_{i+1}_weight'].sum())
                ranks.append(dict(field_id=field,polygon=region,lead_days=lead/24,model=model,event_group=group,
                    cases=len(frame),rank_percentile_group=f'{20*i}–{20*(i+1)}%',fractional_case_count=mass,
                    percent=mass/len(frame)*100,nominal_percent=20))
    return pd.DataFrame(rows),pd.DataFrame(ranks)


def export_paired_report(scores,audit,destination,*,grid_coverage=None):
    """Compact shared overview plus ranks; individual paired values remain in CSV."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    summary,ranks=summarize_paired(scores)
    for name,frame in [('paired_case_scores',scores),('input_audit',audit),('paired_summary',summary),('rank_percentile_counts',ranks)]:
        temporary=out/f'.{name}.tmp.csv';frame.to_csv(temporary,index=False);temporary.replace(out/f'{name}.csv')
    pdf_path=out/'gefs_wn2_native_grid_comparison.pdf';temporary=out/'.comparison.tmp.pdf';index=[]
    with PdfPages(temporary) as pdf:
        fig=plt.figure(figsize=(16,9));fig.text(.06,.89,'GEFS and WN2 · matched forecast comparison',fontsize=24,weight='bold')
        messages=[
            'Scott-approved first analysis: GEFS published 0.5° pressure-level output; WN2 calculation retained.',
            'Same frozen cases, exact initialization/forecast hour/valid time, original polygons, units and ERA5 verifying values.',
            'Climatology: the same historical JPCZ-event ERA5 reference used by Notebook 37 (229 targets in the current study).',
            'Resolution affects 925-hPa wind derivatives and polygon boundary sampling. This does not isolate resolution-independent model skill.',
            'Pressure-level fields retain source-provided below-ground values; no additional terrain mask is applied.',
            'Primary curves use cases complete for BOTH models, BOTH regions and EVERY matched lead, separately per field.',
            'All four-cycle paired scores are retained in CSV. Extra cycles are not pooled into extra members or independent cases.',
            'CRPS ≥ 0, lower is better. CRPSS > 0 means lower mean CRPS than the SAME climatology reference.',
            'GEFS uses 30 perturbed members; control excluded. WN2 uses 64. Fair CRPS is also saved as an ensemble-size sensitivity check.',
            'Rank groups use rank-percentile intervals with fractional boundary allocation, giving both sizes a nominal 20% per group.',
            'Five rank groups and a small case sample do not establish statistical significance or validate operational traffic-light guidance.',
        ]
        if grid_coverage is not None and not grid_coverage.empty:
            for row in grid_coverage.loc[grid_coverage.grid_degrees.eq(.5)].itertuples():
                messages.append(f'{row.polygon}: {row.centre_cells} GEFS grid-cell centres; {row.fully_contained_boxes} full boxes. These are not independent events.')
        if summary.empty:messages.append('NO COMPLETE PRIMARY COMPARISON YET. Read input_audit.csv and finish the listed producer stages; missing is not zero skill.')
        for i,message in enumerate(messages):fig.text(.06,.79-i*.047,message,fontsize=10.5)
        pdf.savefig(fig);plt.close(fig);index.append({'page':1,'title':'GEFS/WN2 comparison: reference, resolution and coverage'})
        if not summary.empty:
            for (field,region),panel in summary.groupby(['field_id','polygon'],sort=False):
                fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
                for j,group in enumerate(GROUPS):
                    sub=panel.loc[panel.event_group.eq(group)]
                    for model in MODELS:
                        line=sub.loc[sub.model.eq(model)].sort_values('lead_days')
                        axes[0,j].plot(line.lead_days,line.mean_crps,'o-',color=COLORS[model],label=model)
                        axes[1,j].plot(line.lead_days,line.crpss_percent,'o-',color=COLORS[model],label=model)
                    reference=sub.loc[sub.model.eq('WN2')].sort_values('lead_days')
                    axes[0,j].plot(reference.lead_days,reference.mean_reference_crps,'k--',label='Historical-event climatology')
                    n=int(sub.cases.max()) if not sub.empty else 0
                    axes[0,j].set(title=f'{group} · N={n}',ylabel=f'CRPS ({sub.units.iloc[0] if len(sub) else ""}); lower is better',ylim=(0,None))
                    axes[1,j].axhline(0,color='.4',ls='--');axes[1,j].set(ylabel='CRPSS (%); higher is better',xlabel='Exact forecast lead (days)')
                    for ax in axes[:,j]:ax.grid(alpha=.2);ax.legend(fontsize=8)
                fig.suptitle(f'{FIELD_TITLES.get(field,field)} | {region}\nGEFS 0.5° / WN2 native grid · paired cases and unchanged ERA5 truth',fontsize=17)
                pdf.savefig(fig);plt.close(fig);index.append({'page':len(index)+1,'title':f'Paired CRPS/CRPSS | {field} | {region}'})
            for (field,region),panel in summary.groupby(['field_id','polygon'],sort=False):
                for day in sorted(panel.lead_days.unique()):
                    fig,axes=plt.subplots(1,3,figsize=(16,6),layout='constrained');x=np.arange(5)
                    for ax,group in zip(axes,GROUPS):
                        for model,offset in (('WN2',-.18),('GEFS',.18)):
                            data=ranks.loc[ranks.field_id.eq(field)&ranks.polygon.eq(region)&ranks.lead_days.eq(day)&ranks.event_group.eq(group)&ranks.model.eq(model)]
                            if len(data):ax.bar(x+offset,data.percent,.36,color=COLORS[model],label=f'{model}: N={int(data.cases.iloc[0])}')
                        ax.axhline(20,color='.4',ls='--');ax.set(title=group,xticks=x,xticklabels=['0–20','20–40','40–60','60–80','80–100'],
                            xlabel='ERA5 rank percentile; low = lower field value',ylabel='Case weight (%)',ylim=(0,100));ax.legend(fontsize=9)
                    fig.suptitle(f'{FIELD_TITLES.get(field,field)} | {region} | {day:g}-day lead\nComparable rank-percentile groups; a boundary rank may split one case between adjacent groups',fontsize=15)
                    pdf.savefig(fig);plt.close(fig);index.append({'page':len(index)+1,'title':f'Paired ranks | {field} | {region} | {day:g} d'})
    from pypdf import PdfReader,PdfWriter
    with PdfWriter() as writer:
        writer.append(PdfReader(temporary),import_outline=False)
        for page in index:writer.add_outline_item(page['title'],page['page']-1)
        writer.write(pdf_path)
    temporary.unlink();pd.DataFrame(index).to_csv(out/'page_index.csv',index=False)
    expected_keys=sorted(audit.review_key.unique()) if not audit.empty else []
    primary_counts={field:int(part.loc[part.in_primary_common_sample,'review_key'].nunique())
                    for field,part in scores.groupby('field_id')} if not scores.empty else {}
    expected_fields=set(audit.field_id) if not audit.empty else set()
    complete=bool(expected_keys and expected_fields and all(primary_counts.get(f,0)==len(expected_keys) for f in expected_fields))
    status=dict(pdf=str(pdf_path),pages=len(index),primary_available=not summary.empty,primary_complete=complete,
        frozen_review_keys=expected_keys,primary_case_counts=primary_counts,
        paired_rows=len(scores),pending_rows=int(audit.status.eq('pending').sum()) if not audit.empty else 0,
        spatial_policy='native grids: GEFS 0.5°, unchanged WN2/ERA5; grid-resolution effects retained',weather_retrieved=False)
    (out/'report_status.json').write_text(json.dumps(status,indent=2));return status


def combine_discussion_overview(wn2_pdf,comparison_root,destination,expected_case_keys):
    """Prepend a current, same-cohort comparison to the compact overview only.

    No change to the large casebook or its existing page indexes. Refuse stale
    scalar inputs even if the same event numbers happen to remain in the catalog.
    """
    import json
    from pathlib import Path
    from pypdf import PdfReader,PdfWriter
    root=Path(comparison_root);status_path=root/'report_status.json'
    if not status_path.is_file():return dict(included=False,reason='Run Notebook 44 to generate the GEFS comparison.')
    status=json.loads(status_path.read_text())
    if not status.get('primary_available'):return dict(included=False,reason='GEFS comparison has no complete primary paired cohort yet.')
    if set(status.get('frozen_review_keys',[]))!=set(expected_case_keys):
        return dict(included=False,reason='GEFS comparison belongs to a different case cohort; retained separately.')
    for record in status.get('input_snapshots',[]):
        path=Path(record['path'])
        if not path.is_file() or path.stat().st_size!=record['size'] or path.stat().st_mtime_ns!=record['mtime_ns']:
            return dict(included=False,reason='Saved verification inputs changed; rerun Notebook 44 before combining.')
    source=Path(status['pdf']);wn2_pdf=Path(wn2_pdf)
    if not source.is_file() or not wn2_pdf.is_file():return dict(included=False,reason='A saved overview PDF is missing.')
    output=Path(destination);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp.pdf')
    import csv
    overview_pages=1
    if (root/'page_index.csv').is_file():
        with (root/'page_index.csv').open() as stream:
            overview_pages=max((int(r['page']) for r in csv.DictReader(stream)
                if r['title'].startswith(('GEFS/WN2 comparison:','Paired CRPS/CRPSS'))),default=1)
    with PdfWriter() as writer:
        reader=PdfReader(source);overview_pages=min(overview_pages,len(reader.pages))
        writer.append(reader,pages=(0,overview_pages),outline_item='GEFS versus WN2 - paired overview',import_outline=True)
        writer.append(PdfReader(wn2_pdf),outline_item='WN2 verification and physical composites',import_outline=True)
        if overview_pages<len(reader.pages):
            writer.append(reader,pages=(overview_pages,len(reader.pages)),outline_item='GEFS versus WN2 - detailed rank diagnostics',import_outline=True)
        writer.write(temporary)
    temporary.replace(output)
    return dict(included=True,pdf=str(output),primary_complete=status.get('primary_complete',False),
                primary_case_counts=status.get('primary_case_counts',{}))
