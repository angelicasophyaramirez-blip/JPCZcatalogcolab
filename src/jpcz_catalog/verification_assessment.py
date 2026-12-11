"""Collective diagnostics and exact CRPS CDF illustrations from saved scalar CSVs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ASSESSMENT_VERSION = 4
ASSESSMENT_GROUPS = ('Vortex', 'Non-vortex')
ASSESSMENT_COLORS = {'All': '#34475a', 'Vortex': '#087f8c', 'Non-vortex': '#b75b23', 'Unknown': '#777777'}
ASSESSMENT_KEYS = ['review_key', 'polygon', 'lead_hours']
ASSESSMENT_REGIONS = ('JPCZ polygon', 'Coastal wedge', 'Combined union')


def saved_roc(probabilities, outcomes):
    """Empirical ROC, including tied probabilities; undefined with one outcome class."""
    p, y = np.asarray(probabilities, float), np.asarray(outcomes, float)
    if p.shape != y.shape or p.ndim != 1 or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('ROC requires finite probabilities in [0,1] and binary outcomes.')
    positives, negatives = int(y.sum()), int((1-y).sum())
    if not positives or not negatives:
        return np.array([]), np.array([]), np.nan
    order = np.argsort(-p, kind='stable'); p, y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p)-1]
    hits = np.r_[0, np.cumsum(y)[ends]]/positives
    false_alarms = np.r_[0, np.cumsum(1-y)[ends]]/negatives
    area = np.sum(np.diff(false_alarms)*(hits[:-1]+hits[1:])/2)
    return false_alarms, hits, float(area)


def crps_cdf_segments(members, observation):
    """Exact intervals: CRPS is the integral of the SQUARED CDF difference."""
    x = np.sort(np.asarray(members, float)); y = float(observation)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not np.isfinite(y):
        raise ValueError('CDF illustration requires finite members and ERA5.')
    support = np.unique(np.r_[x, y]); padding = max(float(np.ptp(support))*.06, .05)
    edges = np.r_[support[0]-padding, support, support[-1]+padding]
    mid = (edges[:-1]+edges[1:])/2
    forecast = np.searchsorted(x, mid, side='right')/len(x)
    observed = (mid >= y).astype(float)
    gap2 = (forecast-observed)**2
    frame = pd.DataFrame(dict(x_from=edges[:-1], x_through=edges[1:], forecast_cdf=forecast,
        era5_step_cdf=observed, squared_cdf_gap=gap2, crps_contribution=np.diff(edges)*gap2))
    return frame, float(frame.crps_contribution.sum())


def _assessment_read(path):
    if not path.is_file(): return pd.DataFrame()
    try: return pd.read_csv(path, float_precision='round_trip')
    except pd.errors.EmptyDataError: return pd.DataFrame()


def _assessment_group(frame):
    known = frame.get('vortex_scan_status', pd.Series('', index=frame.index)).eq('complete')
    category = frame.get('vortex_classification', pd.Series('', index=frame.index))
    return category.where(known & category.isin(ASSESSMENT_GROUPS), 'Unknown')


def load_saved_assessment(result_root):
    """Use original-region scores with their own reference, and add union-region scores."""
    root = Path(result_root)
    folders = [root, *sorted((root/'fields').glob('*')),
               root/'with_combined_union', *sorted((root/'with_combined_union/fields').glob('*'))]
    blocks, seen = [], set()
    for folder in folders:
        scores = _assessment_read(folder/'crps_cases.csv')
        if scores.empty: continue
        required = {*ASSESSMENT_KEYS, 'crps', 'era5_value', 'event_number', 'valid_time_utc',
                    'field', 'pressure_hpa', 'units', 'field_title', 'member_count'}
        if required-set(scores): raise ValueError(f'Incomplete saved score schema: {folder}')
        if scores.duplicated(ASSESSMENT_KEYS).any(): raise ValueError('Duplicate saved case scores.')
        if not np.isfinite(scores[['crps', 'era5_value']].to_numpy()).all() or (scores.crps < 0).any():
            raise ValueError('Invalid saved CRPS or ERA5 values.')
        if 'in_common_sample' in scores:
            scores = scores.loc[scores.in_common_sample.astype(str).str.lower().eq('true')].copy()
        if scores.empty: continue
        if scores[['field', 'pressure_hpa', 'units']].drop_duplicates().shape[0] != 1:
            raise ValueError('Each saved field folder must have one field, level and unit.')
        members = _assessment_read(folder/'member_values.csv')
        if len(members) and 'value' not in members and scores['field'].eq('divergence').all() and 'divergence_1e5_s-1' in members:
            members['value'] = members['divergence_1e5_s-1']
        ranks = _assessment_read(folder/'case_ranks.csv')
        probabilities = _assessment_read(folder/'event_conditioned/all/reliability_probabilities.csv')
        if probabilities.empty:
            probabilities = _assessment_read(folder/'event_group_comparison/group_reliability_probabilities.csv')
        pairs = _assessment_read(folder/'crpss/crpss_cases.csv')
        status_path = folder/'crpss/crpss_status.json'
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        if status.get('status') != 'complete': pairs = pd.DataFrame()
        for region in ASSESSMENT_REGIONS:
            subset = scores.loc[scores.polygon.eq(region)].copy()
            if subset.empty: continue
            first = subset.iloc[0]; key = (first.field, int(first.pressure_hpa), first.units, region)
            if key in seen: continue
            seen.add(key); subset['event_group'] = _assessment_group(subset)
            if len(pairs):
                if any(not pairs[name].eq(first[name]).all() for name in ('field', 'pressure_hpa', 'units')):
                    raise ValueError('Saved climatology pairs use a different field, level or units.')
                needed = [*ASSESSMENT_KEYS, 'crps', 'era5_value', 'reference_crps', 'reference_kind', 'reference_targets']
                matched = pairs.loc[pairs.polygon.eq(region), needed].copy()
                subset = subset.merge(matched, on=ASSESSMENT_KEYS, how='left', suffixes=('', '_paired'), validate='one_to_one')
                usable = subset.reference_crps.notna()
                if not np.isclose(subset.loc[usable, 'crps'], subset.loc[usable, 'crps_paired'], rtol=1e-11, atol=1e-12).all() or not np.isclose(
                    subset.loc[usable, 'era5_value'], subset.loc[usable, 'era5_value_paired'], rtol=1e-11, atol=1e-12).all():
                    raise ValueError('Saved climatology pairs do not match current case scores.')
                if not usable.all() or not np.isfinite(subset.reference_crps).all() or (subset.reference_crps < 0).any():
                    raise ValueError('Complete CRPSS status lacks matching finite paired scores.')
            else:
                subset['reference_crps'] = np.nan; subset['reference_kind'] = ''; subset['reference_targets'] = np.nan
            blocks.append(dict(key=key, scores=subset, members=members.loc[members.polygon.eq(region)].copy() if len(members) else members,
                ranks=ranks.loc[ranks.polygon.eq(region)].copy() if len(ranks) else ranks,
                probabilities=probabilities.loc[probabilities.polygon.eq(region)].copy() if len(probabilities) else probabilities,
                reference_status=status, source=folder))
    if not blocks: raise ValueError('No saved crps_cases.csv found. Reopen/export the completed scalar results first.')
    return blocks


def _assessment_probability_subset(block, scores):
    p = block['probabilities']
    if p.empty: return p
    if p.duplicated(ASSESSMENT_KEYS).any(): raise ValueError('Duplicate saved probability cases.')
    p = p.merge(scores[[*ASSESSMENT_KEYS, 'era5_value']].rename(columns={'era5_value':'_checked_era5'}),
        on=ASSESSMENT_KEYS, how='inner', validate='one_to_one')
    if len(p) != len(scores): return pd.DataFrame()  # No mismatched probability/CRPS samples.
    if not np.isfinite(p[['forecast_probability', 'observed']].to_numpy()).all(): raise ValueError('Nonfinite saved probabilities.')
    saved_roc(p.forecast_probability, p.observed)  # Validate bounds even with one outcome class.
    if not p.direction.isin(['less','greater']).all() or not np.isfinite(p.threshold).all():
        raise ValueError('Invalid saved threshold definition.')
    expected = np.where(p.direction.eq('less'),p._checked_era5.lt(p.threshold),p._checked_era5.gt(p.threshold))
    if not np.array_equal(expected,p.observed.to_numpy()):
        raise ValueError('Saved threshold outcomes do not match current ERA5 values.')
    if len(block['members']):
        lookup = block.setdefault('_member_lookup', {key:frame.value.to_numpy(float)
            for key,frame in block['members'].groupby(ASSESSMENT_KEYS)})
        for row in p.itertuples():
            values=lookup.get((row.review_key,row.polygon,row.lead_hours),np.array([]))
            if len(values)!=64 or not np.isfinite(values).all():
                raise ValueError('Saved probability lacks 64 matching finite members.')
            expected_p=np.mean(values<row.threshold if row.direction=='less' else values>row.threshold)
            if not np.isclose(expected_p,row.forecast_probability,rtol=0,atol=1e-12):
                raise ValueError('Saved probability does not match current ensemble members.')
    return p


def assessment_metrics(blocks):
    rows = []
    for block in blocks:
        scores = block['scores']
        for lead in sorted(scores.lead_hours.unique()):
            for group in ('All', *ASSESSMENT_GROUPS, 'Unknown'):
                case = scores.loc[scores.lead_hours.eq(lead)]
                if group != 'All': case = case.loc[case.event_group.eq(group)]
                if case.empty: continue
                p = _assessment_probability_subset(block, case)
                reference = float(case.reference_crps.mean()) if case.reference_crps.notna().all() else np.nan
                model = float(case.crps.mean())
                winter = pd.to_datetime(case.valid_time_utc, utc=True)
                winter = winter.dt.year+(winter.dt.month >= 11).astype(int)
                leave_out = [float(case.loc[winter.ne(year), 'crps'].mean()) for year in winter.unique() if winter.ne(year).any()]
                first = case.iloc[0]
                rows.append(dict(field=first.field, pressure_hpa=int(first.pressure_hpa), units=first.units,
                    polygon=first.polygon, lead_days=int(lead)//24, event_group=group, cases=case.review_key.nunique(),
                    mean_crps=model, median_crps=float(case.crps.median()), mean_reference_crps=reference,
                    crpss_percent=100*(1-model/reference) if reference > 0 else np.nan,
                    reference_targets=int(case.reference_targets.iloc[0]) if case.reference_targets.notna().all() else np.nan,
                    reference_kind=first.reference_kind, winter_groups=winter.nunique(),
                    leave_one_winter_out_mean_min=min(leave_out) if leave_out else np.nan,
                    leave_one_winter_out_mean_max=max(leave_out) if leave_out else np.nan,
                    threshold_crossings=int(p.observed.sum()) if len(p) else np.nan,
                    non_crossings=int((1-p.observed).sum()) if len(p) else np.nan,
                    mean_probability=float(p.forecast_probability.mean()) if len(p) else np.nan,
                    brier_score=float(np.mean((p.forecast_probability-p.observed)**2)) if len(p) else np.nan,
                    roc_auc=saved_roc(p.forecast_probability, p.observed)[2] if len(p) else np.nan,
                    probability_cases=len(p), preliminary_cases=int(case.reference_product.eq('ERA5T').sum()) if 'reference_product' in case else 0))
    return pd.DataFrame(rows)


def _assessment_number(value, digits=3, signed=False):
    if pd.isna(value): return '--'
    return f'{value:+.{digits}f}' if signed else f'{value:.{digits}f}'


def _assessment_base(title, subtitle):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    fig.text(.045, .958, 'JPCZ  /  WEATHERNEXT 2', fontsize=11, color='#087f8c', weight='bold')
    fig.text(.045, .905, title, fontsize=23, color='#182d3b', weight='bold')
    fig.text(.045, .862, subtitle, fontsize=11, color='#455968')
    return fig


def _assessment_table(ax, data, headers, widths=None, font=10):
    ax.axis('off')
    table = ax.table(cellText=data, colLabels=headers, cellLoc='center', colWidths=widths, bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(font)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('#d9e2e8'); cell.set_linewidth(.6)
        cell.set_facecolor('#e8f0f4' if row == 0 else ('#f5f8fa' if row % 2 == 0 else 'white'))
        if row == 0: cell.set_text_props(weight='bold', color='#182d3b')
        if row == 0 and len(data)>12: cell.set_height(cell.get_height()*1.8)
    return table


def plot_collective_assessment(blocks, metrics):
    """First page: both event categories, all regions/leads, and explicit benchmarks."""
    first = blocks[0]['scores'].iloc[0]
    all_cases = pd.concat([b['scores'] for b in blocks]).drop_duplicates('review_key')
    dates = pd.to_datetime(all_cases.valid_time_utc, utc=True)
    preliminary = int(all_cases.reference_product.eq('ERA5T').sum()) if 'reference_product' in all_cases else 0
    reference_counts = sorted(metrics.reference_targets.dropna().astype(int).unique())
    reference_label = ('historical JPCZ-event climatology; '+' / '.join(map(str,reference_counts))+' past targets'
                       if reference_counts else 'matching historical reference unavailable')
    fig = _assessment_base('Collective forecast assessment',
        f'{first.field_title} | {len(all_cases)} observed JPCZ cases | 64 members | {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d} | preliminary ERA5T: {preliminary}')
    if metrics.lead_days.nunique() > 3:
        fig.set_size_inches(16, 13)
    headers = ['Region', 'Lead', 'CRPS', 'Ref.\nCRPS', 'CRPSS\n(%)', 'Brier', 'ROC\nAUC']
    for index, group in enumerate(ASSESSMENT_GROUPS):
        frame = metrics.loc[metrics.event_group.eq(group)].copy()
        n = all_cases.loc[all_cases.event_group.eq(group), 'review_key'].nunique()
        left = .045+index*.48
        fig.text(left, .801, f'{group}  |  N = {n}', fontsize=16, weight='bold', color=ASSESSMENT_COLORS[group])
        data = [[row.polygon.replace('JPCZ polygon', 'JPCZ').replace('Coastal wedge', 'Coastal').replace('Combined union', 'Union'),
            f'{row.lead_days} d', _assessment_number(row.mean_crps), _assessment_number(row.mean_reference_crps),
            _assessment_number(row.crpss_percent, 1, True), _assessment_number(row.brier_score),
            _assessment_number(row.roc_auc, 2)] for row in frame.itertuples()]
        ax = fig.add_axes([left, .32, .43, .435])
        if data: _assessment_table(ax, data, headers, [.20,.09,.14,.14,.15,.14,.14], font=11)
        else: ax.axis('off'); ax.text(.1,.5,'No complete cases in this category.')
    middle = sorted(metrics.lead_days.unique())[len(metrics.lead_days.unique())//2]
    mid = metrics.loc[metrics.event_group.eq('All') & metrics.lead_days.eq(middle)]
    positive = ', '.join(mid.loc[mid.crpss_percent.gt(0), 'polygon']) or 'none'
    missing = ', '.join(mid.loc[mid.crpss_percent.isna(), 'polygon'])
    finding = f'All cases at {middle} days: positive sample CRPSS in {positive}.'
    if missing: finding += f' Reference unavailable: {missing}.'
    fig.text(.045, .245, finding, fontsize=11, weight='bold', color='#182d3b')
    fig.text(.045, .145, 'CRPS: nonnegative loss; 0 is perfect. Compare with the reference for the same cases.\n'
        'CRPSS: positive = lower mean error than reference; 0 = tie; negative = worse.\n'
        f'Reference: {reference_label}.\n'
        f'CRPS / reference CRPS units: {first.units}. -- is unavailable, not zero skill.', fontsize=10.5, linespacing=1.5)
    fig.text(.545, .145, 'Brier: threshold-probability error; 0 is perfect. No Brier skill claim is inferred.\n'
        'ROC AUC: discrimination; 0.5 is the nominal no-discrimination reference.\n'
        'Few crossings/non-crossings make AUC uncertain; counts are on the detail pages.', fontsize=11, linespacing=1.5)
    fig.text(.045, .075, 'Evidence limits: 39 cases remain 39 cases across leads/regions; members do not add verifying events.\n'
        'Results are event-conditioned, descriptive estimates. Five bins/CORP do not remove sampling uncertainty.\n'
        'Category differences are not significance tests. A union-area mean does not verify spatial placement.', fontsize=10, color='#455968')
    # Counts vary with future catalogs: avoid a hard-coded case-count statement.
    fig.texts[-1].set_text(fig.texts[-1].get_text().replace('39 cases remain 39 cases', f'{len(all_cases)} cases remain {len(all_cases)} cases'))
    fig.text(.045,.02,'Methods: Ebert (2007), Verification of Probability Forecasts; ECMWF CRPSS guidance. '
        'Saved CSVs, page indexes and settings provide provenance.',fontsize=8.5,color='#455968')
    return fig


def plot_assessment_detail(block, metrics, lead, *, prioritize_continuous=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    scores = block['scores'].loc[block['scores'].lead_hours.eq(lead)]
    first = scores.iloc[0]
    fig = _assessment_base(f'{first.polygon}  |  {lead//24}-day lead',
        f'{first.field_title} | same complete cases across diagnostics | ERA5-event-conditioned sample')
    axes = [fig.add_axes([.055+i*.32, .40, .27, .36]) for i in range(3)]
    rank_ax, rel_ax, roc_ax = axes
    rank_ax.axhline(20, color='#777777', ls='--', lw=1)
    rank_ax.set(title='Ensemble ranks', xticks=np.arange(5), xticklabels=['1-13','14-26','27-39','40-52','53-65'],
                xlabel='ERA5 rank; low = '+('more convergence' if first.field=='divergence' else 'smaller field value'),
                ylabel='Cases within category (%)', ylim=(0, 105))
    rel_ax.plot([0,1],[0,1],ls='--',color='#777777',lw=1)
    rel_ax.set(title='Reliability | 5 fixed bins', xlabel='Mean forecast probability in bin', ylabel='Observed crossing frequency', xlim=(-.03,1.03), ylim=(-.03,1.03))
    roc_ax.plot([0,1],[0,1],ls='--',color='#777777',lw=1)
    roc_ax.set(title='ROC | empirical, no fitted smoothing', xlabel='False alarm rate', ylabel='Hit rate', xlim=(-.03,1.03), ylim=(-.03,1.03))
    for ax in (rel_ax, roc_ax):
        ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes: ax.grid(alpha=.15); ax.tick_params(labelsize=9)
    occupied = {}
    for i, group in enumerate(ASSESSMENT_GROUPS):
        case = scores.loc[scores.event_group.eq(group)]; color = ASSESSMENT_COLORS[group]
        if case.empty: continue
        ranks = block['ranks']
        if len(ranks):
            ranks = ranks.merge(case[ASSESSMENT_KEYS], on=ASSESSMENT_KEYS, how='inner', validate='one_to_one')
            if len(ranks) == len(case):
                values = np.bincount((ranks.era5_rank.to_numpy(int)-1)//13, minlength=5)
                rank_ax.bar(np.arange(5)+(i-.5)*.36, 100*values/len(case), .36, color=color, label=f'{group} N={len(case)}')
        p = _assessment_probability_subset(block, case)
        occupied[group] = '--'
        if p.empty: continue
        ids = np.minimum((p.forecast_probability.to_numpy()*5).astype(int), 4)
        x, y, counts = [], [], []
        for number in range(5):
            rows = p.loc[ids == number]
            if len(rows): x.append(rows.forecast_probability.mean()); y.append(rows.observed.mean()); counts.append(len(rows))
        occupied[group] = f'{len(counts)}/5; min n={min(counts)}'
        rel_ax.plot(x, y, 'o-', color=color, lw=1.8, label=group)
        fpr, tpr, auc = saved_roc(p.forecast_probability, p.observed)
        if len(fpr): roc_ax.plot(fpr, tpr, 'o-', markersize=3, color=color, label=f'{group}: {auc:.2f}')
    if prioritize_continuous:
        rel_ax.clear(); roc_ax.clear()
        for group in ASSESSMENT_GROUPS:
            line = metrics.loc[metrics.polygon.eq(first.polygon) & metrics.event_group.eq(group)].sort_values('lead_days')
            rel_ax.plot(line.lead_days, line.crpss_percent, 'o-', color=ASSESSMENT_COLORS[group], label=group)
        rel_ax.axhline(0, color='.35', linestyle='--', linewidth=1)
        rel_ax.axvline(lead//24, color='.65', linestyle=':', linewidth=1)
        rel_ax.set(title='CRPSS against historical reference', xlabel='Forecast lead (days)', ylabel='CRPSS (%)',
                   xticks=sorted(metrics.lead_days.unique()))
        current = metrics.loc[metrics.polygon.eq(first.polygon) & metrics.lead_days.eq(lead//24)
                              & metrics.event_group.isin(ASSESSMENT_GROUPS)].set_index('event_group').reindex(ASSESSMENT_GROUPS)
        x = np.arange(len(ASSESSMENT_GROUPS))
        roc_ax.bar(x-.18, current.mean_crps, .36, label='WN2 CRPS', color='#087f8c')
        roc_ax.bar(x+.18, current.mean_reference_crps, .36, label='Reference CRPS', color='#b75b23')
        roc_ax.set(title='Mean error at this lead', xticks=x, xticklabels=ASSESSMENT_GROUPS,
                   ylabel=f'CRPS ({first.units})')
        for ax in (rel_ax, roc_ax): ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles: ax.legend(fontsize=8, loc='best')
    table_rows = []
    panel = metrics.loc[metrics.polygon.eq(first.polygon) & metrics.lead_days.eq(lead//24)]
    for group in ('All', *ASSESSMENT_GROUPS):
        rows = panel.loc[panel.event_group.eq(group)]
        if rows.empty: continue
        row = rows.iloc[0]
        outcomes = '--' if pd.isna(row.threshold_crossings) else f'{int(row.threshold_crossings)} / {int(row.non_crossings)}'
        table_rows.append([group, str(row.cases), outcomes, _assessment_number(row.mean_crps), _assessment_number(row.mean_reference_crps),
            _assessment_number(row.crpss_percent,1,True), _assessment_number(row.brier_score), _assessment_number(row.roc_auc,2), occupied.get(group,'see counts')])
    _assessment_table(fig.add_axes([.045,.205,.92,.13]), table_rows,
        ['Group','N','Cross / non','Mean CRPS','Ref. CRPS','CRPSS (%)','Brier','ROC AUC','Populated bins'],
        [.13,.05,.12,.11,.11,.10,.09,.09,.10], font=10)
    p = _assessment_probability_subset(block, scores)
    criterion = 'Probability diagnostic unavailable: no matching saved probability/outcome pairs.'
    if len(p):
        row = p.iloc[0]; criterion = f"Criterion: instantaneous regional mean {'<' if row.direction=='less' else '>'} {row.threshold:g} {row.units}."
    fig.text(.045,.145,criterion,fontsize=10,color='#455968')
    sensitivity = []
    for row in panel.loc[panel.event_group.isin(ASSESSMENT_GROUPS)].itertuples():
        sensitivity.append(f'{row.event_group}: {row.winter_groups} winter groups; leave-one-winter-out mean CRPS '
            f'{_assessment_number(row.leave_one_winter_out_mean_min)} to {_assessment_number(row.leave_one_winter_out_mean_max)}')
    fig.text(.045,.087,'\n'.join(sensitivity),fontsize=10,color='#455968')
    fig.text(.045,.025,'Sensitivity ranges are not confidence intervals. No significance claim is made. '
        'ROC is undefined with no crossings or no non-crossings.\nNominal rank uniformity is a diagnostic reference; ERA5-based case selection affects its interpretation. '
        'CRPS units: '+str(first.units)+'.', fontsize=9,color='#455968')
    return fig


def plot_case_crps_cdf(block, review_key):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    case = block['scores'].loc[block['scores'].review_key.eq(review_key)].sort_values('lead_hours')
    first = case.iloc[0]; rows = list(case.itertuples())
    fig = _assessment_base(f'Event {int(first.event_number)}  |  {first.polygon}  |  {first.event_group}',
        f'{first.field_title} | verifying {first.valid_time_utc} | {first.get("reference_product", "reference product not recorded")} | 64 saved members')
    columns = min(3, len(rows)); bands = (len(rows)+columns-1)//columns
    if bands > 1: fig.set_size_inches(16, 9+4*(bands-1))
    step=3 if bands>1 else 2
    heights=([3,1.35,.8]*bands if bands>1 else [3,1.35])+[1.2+.25*max(0,len(rows)-3)]
    grid = fig.add_gridspec(len(heights), columns, left=.06, right=.97, bottom=.16, top=.80 if bands>1 else .77,
        height_ratios=heights, hspace=.20 if bands>1 else .45, wspace=.24)
    segments, table = [], []
    for column, row in enumerate(rows):
        members = block['members']
        member_rows = members.loc[members.review_key.eq(review_key) & members.lead_hours.eq(row.lead_hours)]
        values = member_rows['value'].to_numpy(float)
        if len(values) != 64 or member_rows.member.nunique() != 64 or int(row.member_count) != 64:
            raise ValueError('CDF page requires 64 distinct saved members per case/lead.')
        segment, integral = crps_cdf_segments(values, row.era5_value)
        if not np.isclose(integral, row.crps, rtol=1e-10, atol=1e-11): raise ValueError('Saved CRPS differs from its member/ERA5 CDF integral.')
        edges = np.r_[segment.x_from.to_numpy(), segment.x_through.iloc[-1]]
        band, cell = divmod(column, columns)
        ax = fig.add_subplot(grid[step*band,cell]); gap = fig.add_subplot(grid[step*band+1,cell], sharex=ax)
        ax.stairs(segment.forecast_cdf, edges, baseline=None, color='#087f8c', lw=2, label='WN2 ensemble CDF')
        ax.stairs(segment.era5_step_cdf, edges, baseline=None, color='#c36a1b', lw=2, label='ERA5 step CDF')
        ax.set(title=f'{int(row.lead_days)}-day lead | CRPS = {row.crps:.3f}', ylim=(-.03,1.03), ylabel='Cumulative probability')
        ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.15)
        if column == 0: ax.legend(fontsize=8,loc='best')
        gap.stairs(segment.squared_cdf_gap, edges, fill=True, color='#7799ad', alpha=.65)
        gap.set(ylabel='Squared gap', xlabel=f'Regional mean ({row.units})', ylim=(0,1.03))
        gap.grid(alpha=.12)
        ax.tick_params(labelsize=9); gap.tick_params(labelsize=9)
        ax.tick_params(axis='x',labelbottom=False)
        segment['lead_days'] = row.lead_days; segment['event_number'] = row.event_number; segment['polygon'] = row.polygon
        segments.append(segment)
        table.append([str(row.lead_days), f'{row.era5_value:.3f}', f'{np.min(values):.3f} / {np.median(values):.3f} / {np.max(values):.3f}',
            f'{row.crps:.3f}', _assessment_number(row.reference_crps),
            _assessment_number(row.reference_crps-row.crps,3,True) if pd.notna(row.reference_crps) else '--'])
    _assessment_table(fig.add_subplot(grid[-1,:]), table,
        ['Lead (d)','ERA5','Members: min / median / max','WN2 CRPS','Ref. CRPS','Ref - WN2'], [.09,.12,.34,.14,.14,.17], font=10)
    fig.text(.045,.09,'CRPS = integral of (forecast CDF - ERA5 step CDF)^2. The shaded LOWER panels have area equal to CRPS.\n'
        'CRPS is nonnegative; 0 is perfect. Negative divergence means convergence, not negative error. '
        'Ref - WN2 > 0 means lower case error than the saved reference.',fontsize=10,color='#455968')
    fig.text(.045,.035,'Reference values are shown only when matching paired scores were saved. -- is unavailable. '
        'Individual-case improvement is not an aggregate skill percentage.\n'
        'This scores regional means at the verifying target, not spatial displacement or the full duration-based JPCZ detector.',fontsize=9,color='#455968')
    return fig, pd.concat(segments,ignore_index=True)


def export_saved_assessment(result_root, destination, *, include_case_cdfs=True, case_limit=None,
                            prioritize_continuous=False):
    """Saved-only PDF/PNG/CSV assessment; unchanged individual CDF pages are reused."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from pypdf import PdfReader, PdfWriter
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    blocks = load_saved_assessment(result_root); metrics = assessment_metrics(blocks)
    metrics.to_csv(destination/'collective_statistics.csv', index=False)
    summary = destination/'collective_summary.pdf'; summary_temp = destination/'.collective_summary.tmp.pdf'
    pages, field_groups = [], {}
    for block in blocks: field_groups.setdefault(block['key'][:3], []).append(block)
    with plt.rc_context({'pdf.fonttype':3, 'ps.fonttype':3}), PdfPages(summary_temp) as pdf:
        for key, selected in field_groups.items():
            selected_metrics = metrics.loc[metrics.field.eq(key[0]) & metrics.pressure_hpa.eq(key[1]) & metrics.units.eq(key[2])]
            fig = plot_collective_assessment(selected, selected_metrics)
            pages.append(dict(page=len(pages)+1, title=f'Collective assessment | {key[0]} {key[1]} hPa'))
            pdf.savefig(fig); fig.savefig(destination/f'summary_{len(pages):03d}.png',dpi=150); plt.close(fig)
            for block in selected:
                for lead in sorted(block['scores'].lead_hours.unique()):
                    fig = plot_assessment_detail(block, selected_metrics, lead, prioritize_continuous=prioritize_continuous)
                    pages.append(dict(page=len(pages)+1,title=f'{key[0]} {key[1]} hPa | {block["key"][3]} | {lead//24} days'))
                    pdf.savefig(fig); fig.savefig(destination/f'summary_{len(pages):03d}.png',dpi=150); plt.close(fig)
    bookmarked_temp = destination/'.collective_summary.bookmarked.tmp.pdf'
    with PdfWriter() as bookmarked:
        bookmarked.append(PdfReader(summary_temp), import_outline=False)
        for page in pages: bookmarked.add_outline_item(page['title'], page['page']-1)
        bookmarked.write(bookmarked_temp)
    bookmarked_temp.replace(summary); summary_temp.unlink()
    pd.DataFrame(pages).to_csv(destination/'summary_page_index.csv',index=False)
    case_pdf = destination/'event_crps_cdfs.pdf'; case_index = []
    if include_case_cdfs:
        with PdfWriter() as combined, plt.rc_context({'pdf.fonttype':3, 'ps.fonttype':3}):
            for block in blocks:
                events = block['scores'][['review_key','event_number','valid_time_utc','event_group']].drop_duplicates('review_key').sort_values(['valid_time_utc','event_number'])
                events = events.assign(_category_order=events.event_group.map({'Vortex':0,'Non-vortex':1,'Unknown':2})).sort_values(
                    ['_category_order','valid_time_utc','event_number'])
                if case_limit is not None: events=events.head(case_limit)
                for event in events.itertuples():
                    tag=hashlib.sha256(str(block['key']).encode()).hexdigest()[:10]
                    stem=destination/'case_cdfs'/tag/f'event_{int(event.event_number):04d}'
                    stem.parent.mkdir(parents=True,exist_ok=True)
                    case = block['scores'].loc[block['scores'].review_key.eq(event.review_key)]
                    members = block['members'].loc[block['members'].review_key.eq(event.review_key)].sort_values(['lead_hours','member'])
                    signature=hashlib.sha256((str(ASSESSMENT_VERSION)+case.to_json(orient='split',double_precision=15)+members.to_json(orient='split',double_precision=15)).encode()).hexdigest()
                    marker=stem.with_suffix('.json'); cached=False
                    if marker.is_file() and all(stem.with_suffix(ext).is_file() for ext in ('.pdf','.png','.csv')):
                        try: cached=json.loads(marker.read_text()).get('signature')==signature
                        except (OSError,ValueError): pass
                    if not cached:
                        fig, segments=plot_case_crps_cdf(block,event.review_key)
                        fig.savefig(stem.with_suffix('.pdf')); fig.savefig(stem.with_suffix('.png'),dpi=150); plt.close(fig)
                        segments.to_csv(stem.with_suffix('.csv'),index=False)
                        marker.write_text(json.dumps(dict(signature=signature)))
                    combined.append(PdfReader(stem.with_suffix('.pdf')),outline_item=f'#{event.event_number} | {event.event_group} | {block["key"][3]}')
                    case_index.append(dict(page=len(case_index)+1,event_number=int(event.event_number),review_key=event.review_key,
                        valid_time_utc=str(event.valid_time_utc),
                        field=block['key'][0],pressure_hpa=block['key'][1],polygon=block['key'][3],event_group=event.event_group,
                        pdf=str(stem.with_suffix('.pdf')),status='cached' if cached else 'exported'))
            temporary=destination/'.event_crps_cdfs.tmp.pdf'; combined.write(temporary)
        temporary.replace(case_pdf)
        pd.DataFrame(case_index).to_csv(destination/'event_cdf_page_index.csv',index=False)
    metadata=dict(summary_pages=len(pages),case_cdf_pages=len(case_index),weather_retrieved=False,
        lead_hours=sorted(set(int(lead) for block in blocks for lead in block['scores'].lead_hours)),
        main_figures='ranks and CRPSS first' if prioritize_continuous else 'ranks, reliability and ROC',
        sources=[str(block['source']) for block in blocks],probability_bins=5,rank_groups=5,
        sensitivity='leave-one-winter-out mean CRPS range; NOT a confidence interval',
        inference='descriptive estimates; no significance test; event-conditioned sample',
        roc='empirical ROC with tied probabilities grouped; undefined for a single outcome class',
        crps='saved nonnegative empirical-CDF loss; exact squared-gap integral checked for every illustrated case',
        methods_references=['https://www.ecmwf.int/sites/default/files/elibrary/2007/15489-verification-probability-forecasts.pdf',
            'https://www.ecmwf.int/en/newsletter/153/meteorology/25-years-ensemble-forecasting-ecmwf'])
    (destination/'assessment_settings.json').write_text(json.dumps(metadata,indent=2))
    generated = [summary, destination/'collective_statistics.csv', destination/'summary_page_index.csv',
        destination/'assessment_settings.json', *[destination/f'summary_{i+1:03d}.png' for i in range(len(pages))]]
    if include_case_cdfs:
        generated.extend([case_pdf, destination/'event_cdf_page_index.csv'])
        for record in case_index:
            generated.extend(Path(record['pdf']).with_suffix(ext) for ext in ('.pdf','.png','.csv','.json'))
    return dict(summary_pdf=summary,case_pdf=case_pdf if include_case_cdfs else None,
        generated_files=generated,metrics=metrics,metadata=metadata)
