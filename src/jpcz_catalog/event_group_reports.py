"""Observed vortex/non-vortex comparisons using saved scalar verification tables.

Event categories and spatial averaging regions are independent axes. Nothing here
infers PV-source attribution, changes detector boundaries, or retrieves weather.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .weathernext_atlas import vortex_classification, POLYGONS
from .ensemble_verification import (
    verification_subset, rank_histogram_counts, continuous_ranked_scores,
    continuous_score_summary, reliability_probabilities, reliability_bin_counts,
    atomic_json_file,
    verification_regions, REGION_TAGS, LEAD_HOURS,
)

EVENT_GROUPS = ('Vortex', 'Non-vortex', 'Unknown')
GROUP_COLORS = {'Vortex': '#067f8c', 'Non-vortex': '#b45c23', 'Unknown': '#667580'}


def event_verification_group(record):
    # Saved rank tables retain the checked classification/status, but do not
    # necessarily carry the original boolean flag from the catalog screen.
    if record.get('vortex_scan_status') != 'complete':
        return 'Unknown'
    classification = record.get('vortex_classification')
    if classification not in EVENT_GROUPS[:2]:
        classification = vortex_classification(record)
    return classification if classification in EVENT_GROUPS[:2] else 'Unknown'


def group_event_accounting(tables, catalog=None):
    """One row per selected event, including unknown screens and missing forecasts."""
    ranks = tables['case_ranks']
    base = catalog if catalog is not None else ranks
    if base.empty:
        return pd.DataFrame(columns=['event_number', 'review_key', 'event_group', 'used_in_common_sample'])
    if catalog is not None and base.review_key.duplicated().any():
        raise ValueError('Duplicate catalog event identities in the group audit.')
    rows = []
    complete = set(ranks.loc[ranks.in_common_sample, 'review_key']) if len(ranks) else set()
    statuses = tables.get('batch_status', pd.DataFrame())
    for row in base.drop_duplicates('review_key').to_dict('records'):
        key = row['review_key']
        status = statuses.loc[statuses.review_key.eq(key)] if 'review_key' in statuses else pd.DataFrame()
        errors = []
        for name in ('era5_error', 'wn2_error'):
            if name in status:
                errors.extend(str(x) for x in status[name].dropna().unique() if str(x).strip())
        rows.append(dict(event_number=row['event_number'], review_key=key,
            event_group=event_verification_group(row),
            vortex_scan_status=row.get('vortex_scan_status', 'not_scanned'),
            vortex_screen_signature=row.get('vortex_screen_signature', ''),
            used_in_common_sample=key in complete, input_errors=' | '.join(errors),
            event_start=row.get('event_start', ''), event_peak=row.get('event_peak', ''),
            event_end=row.get('event_end', '')))
    return pd.DataFrame(rows)


def _save_group_figure(figure, destination, stem):
    import matplotlib.pyplot as plt
    try:
        for extension in ('png', 'pdf'):
            figure.savefig(destination / f'{stem}.{extension}', dpi=180)
    finally:
        plt.close(figure)


def group_rank_comparison(tables):
    """Within-group percentages make unequal event counts explicit, not extra cases."""
    import matplotlib.pyplot as plt
    rows = []
    counts = {}
    for group in EVENT_GROUPS:
        ranks = verification_subset(tables, group)
        count = ranks.loc[ranks.in_common_sample, 'review_key'].nunique() if len(ranks) else 0
        counts[group] = count
        if count:
            frame = rank_histogram_counts(ranks, grouped=True).assign(event_group=group)
            frame['percent_of_group'] = 100 * frame.case_count / frame.matched_events
            rows.append(frame)
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    regions = verification_regions(tables['case_ranks'])
    fig, axes = plt.subplots(len(regions), len(LEAD_HOURS), figsize=(4.7*len(LEAD_HOURS), 4.25*len(regions)), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.07, right=.98, top=.79, bottom=.15, hspace=.46)
    for region_index, region in enumerate(regions):
        for lead_index, lead in enumerate(LEAD_HOURS):
            ax = axes[region_index, lead_index]
            for index, group in enumerate(EVENT_GROUPS[:2]):
                if not counts[group]:
                    continue
                panel = frame.loc[frame.event_group.eq(group) & frame.polygon.eq(region) & frame.lead_days.eq(lead // 24)]
                ax.bar(np.arange(5) + (index - .5) * .36, panel.percent_of_group, width=.35,
                       color=GROUP_COLORS[group], label=f'{group}: N={counts[group]}')
            ax.axhline(20, color='.4', linestyle='--', linewidth=1)
            ax.set(title=f'{region} | {lead // 24}-day lead', xticks=range(5),
                   xticklabels=['1–13', '14–26', '27–39', '40–52', '53–65'],
                   xlabel='ERA5 rank group', ylabel='Events within category (%)')
            ax.set_ylim(0, 105)
            if region_index == lead_index == 0 and any(counts[g] for g in EVENT_GROUPS[:2]):
                ax.legend(fontsize=9)
            if not any(counts[g] for g in EVENT_GROUPS[:2]):
                ax.text(.5, .5, 'No completed vortex/non-vortex cases', transform=ax.transAxes, ha='center')
    title = str(tables['case_ranks'].field_title.iloc[0]) if len(tables['case_ranks']) and 'field_title' in tables['case_ranks'] else 'Selected field'
    fig.suptitle(f'Vortex versus non-vortex | {title}\nFive rank groups; the same complete cases at each lead within a category', y=.97, fontsize=15)
    fig.text(.07, .04, f"Unknown cases: {counts['Unknown']}; retained in the audit and separate exports. "
        'Dashed: nominal uniform reference (20%).\nERA5-event selection can affect rank distributions. '
        'Categories are observed vortex associations, not PV-source attribution.', fontsize=9)
    return fig, frame


def group_crps_comparison(tables):
    import matplotlib.pyplot as plt
    frames = [continuous_ranked_scores(tables, group=group).assign(event_group=group) for group in EVENT_GROUPS]
    scores = pd.concat(frames, ignore_index=True)
    summaries = [continuous_score_summary(frame).assign(event_group=group)
                 for group, frame in zip(EVENT_GROUPS, frames) if len(frame)]
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    regions = verification_regions(tables['case_ranks'])
    if len(regions) > 2:
        fig = plt.figure(figsize=(10.5, 17))
        grid = fig.add_gridspec(2*len(regions), 1, height_ratios=[3.1, 1.2]*len(regions),
            left=.10, right=.97, top=.90, bottom=.10, hspace=.50)
        axes = [fig.add_subplot(grid[2*i, 0]) for i in range(len(regions))]
        table_axes = [fig.add_subplot(grid[2*i+1, 0]) for i in range(len(regions))]
        for table_ax in table_axes: table_ax.axis('off')
    else:
        fig, axes = plt.subplots(1, len(regions), figsize=(6*len(regions), 7.5))
        fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.40, wspace=.27)
        table_axes = axes
    for ax, table_ax, region in zip(axes, table_axes, regions):
        table_rows = []
        for group in EVENT_GROUPS[:2]:
            panel = summary.loc[summary.event_group.eq(group) & summary.polygon.eq(region)].sort_values('lead_days') if len(summary) else pd.DataFrame()
            if panel.empty:
                table_rows.append([group, '0', *(['—']*len(LEAD_HOURS))])
                continue
            ax.plot(panel.lead_days, panel.mean_crps, 'o-', color=GROUP_COLORS[group], label=group)
            table_rows.append([group, str(int(panel.cases.iloc[0])), *[f'{x:.3f}' for x in panel.mean_crps]])
        ax.set(title=region, xticks=[lead//24 for lead in LEAD_HOURS], xlabel='Forecast lead (days)', ylabel='Mean case CRPS')
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend()
        table = table_ax.table(cellText=table_rows, colLabels=['Category', 'N', *[f'{lead//24} d' for lead in LEAD_HOURS]],
            cellLoc='center', colWidths=[.29, .11, *([.60/len(LEAD_HOURS)]*len(LEAD_HOURS))],
            bbox=[0, 0, 1, 1] if len(regions)>2 else [0, -.65, 1, .40])
        table.auto_set_font_size(False); table.set_fontsize(9)
    title = scores.field_title.iloc[0] if len(scores) else 'Selected field'
    units = scores.units.iloc[0] if len(scores) else 'field units'
    fig.suptitle(f'Vortex versus non-vortex | {title}\nMean of individual-case CRPS; lower is better', y=.96, fontsize=15)
    fig.text(.08, .06, f'CRPS units: {units}. Spatial regions remain separate. '
        '64 members describe each forecast; N counts events.\n'
        'Differences in event intensity/variability can affect raw CRPS. '
        'Use matched CRPSS for the reference comparison.\nUnknown cases remain separate; no upper-/lower-level forcing label is inferred.', fontsize=9)
    return fig, scores, summary


def group_reliability_comparison(probabilities, region, lead, *, n_bins=5, field_title='Selected field'):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12.5, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[3.1, 1.3], left=.08, right=.97, top=.81, bottom=.13, hspace=.40, wspace=.27)
    for col, group in enumerate(EVENT_GROUPS[:2]):
        ax = fig.add_subplot(grid[0, col])
        table_ax = fig.add_subplot(grid[1, col]); table_ax.axis('off')
        panel = probabilities.loc[probabilities.event_group.eq(group) & probabilities.polygon.eq(region) & probabilities.lead_hours.eq(lead)]
        ax.plot([0, 1], [0, 1], '--', color='.35', label='Perfect reliability')
        ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel='Mean forecast probability in bin', ylabel='Observed ERA5 crossing frequency')
        ax.set_xticks(np.linspace(0, 1, 6), labels=[f'{x}%' for x in range(0, 101, 20)])
        ax.set_yticks(np.linspace(0, 1, 6), labels=[f'{x}%' for x in range(0, 101, 20)])
        ax.grid(alpha=.2)
        ax.set_title(f'{group} | N={len(panel)}')
        if panel.empty:
            ax.text(.5, .5, 'No completed cases in this category', ha='center', transform=ax.transAxes)
            continue
        bins = reliability_bin_counts(panel, n_bins=n_bins)
        used = bins.loc[bins.case_count.gt(0)]
        ax.plot(used.mean_forecast_probability, used.observed_frequency, 'o-', color=GROUP_COLORS[group])
        rows = [[f'{100*r.probability_from:g}–{100*r.probability_through:g}%', str(int(r.case_count)),
                 f'{int(r.observed_count)}/{int(r.case_count)}' if r.case_count else '—',
                 f'{100*r.observed_frequency:.0f}%' if r.case_count else '—'] for r in bins.itertuples()]
        table = table_ax.table(cellText=rows, colLabels=['Probability bin', 'Cases', 'Crossings', 'Frequency'],
            colWidths=[.34, .18, .25, .23], bbox=[0, 0, 1, 1], cellLoc='center')
        table.auto_set_font_size(False); table.set_fontsize(9)
    first = probabilities.iloc[0] if len(probabilities) else None
    if first is not None:
        operator = '<' if first['direction'] == 'less' else '>'
        unit_join = ' × ' if first.get('field') == 'divergence' else ' '
        criterion = f"{operator} {first['threshold']:g}{unit_join}{first['units']}"
    else:
        criterion = 'configured crossing'
    fig.suptitle(f'Vortex versus non-vortex | {field_title}\n{region} | {lead // 24}-day lead | {n_bins} fixed probability bins', fontsize=15, y=.97)
    fig.text(.08, .86, f'Instantaneous polygon mean {criterion}', fontsize=10)
    fig.text(.08, .035, 'ERA5-event-conditioned threshold crossings; not full-detector JPCZ occurrence probabilities.\n'
        'Empty bins are shown as empty, not zero frequency. Binning does not add independent events. '
        'Above diagonal: crossings more frequent than forecast.', fontsize=9)
    return fig


def export_event_group_comparisons(runs, catalog=None, *, n_bins=5):
    """Create subgroup comparisons from existing member/reference/rank tables only."""
    destinations = []
    for run in runs:
        tables = run['tables']
        destination = Path(run['directory']) / 'event_group_comparison'
        destination.mkdir(parents=True, exist_ok=True)
        accounting = group_event_accounting(tables, catalog)
        accounting.to_csv(destination / 'event_category_audit.csv', index=False)
        counts = []
        for group in EVENT_GROUPS:
            frame = accounting.loc[accounting.event_group.eq(group)]
            counts.append(dict(event_group=group, selected_events=len(frame),
                usable_events=int(frame.used_in_common_sample.sum()),
                unavailable_events=int((~frame.used_in_common_sample).sum())))
        pd.DataFrame(counts).to_csv(destination / 'event_category_counts.csv', index=False)
        if tables['case_ranks'].empty or not tables['case_ranks'].in_common_sample.any():
            atomic_json_file(destination / 'comparison_settings.json', dict(status='no_complete_cases', **{'counts': counts}))
            destinations.append(destination)
            continue
        fig, ranks = group_rank_comparison(tables)
        _save_group_figure(fig, destination, 'rank_comparison_5groups')
        ranks.to_csv(destination / 'rank_comparison_counts.csv', index=False)
        fig, scores, summary = group_crps_comparison(tables)
        _save_group_figure(fig, destination, 'crps_comparison')
        scores.to_csv(destination / 'group_case_crps.csv', index=False)
        summary.to_csv(destination / 'group_crps_summary.csv', index=False)
        threshold = run['config'].get('threshold')
        if threshold is not None:
            regions = verification_regions(tables['case_ranks'])
            frames = [reliability_probabilities(tables['member_values'], verification_subset(tables, group),
                {region: float(threshold) for region in regions}, direction=run['config'].get('direction', 'less')).assign(event_group=group)
                for group in EVENT_GROUPS]
            probabilities = pd.concat(frames, ignore_index=True)
            probabilities.to_csv(destination / 'group_reliability_probabilities.csv', index=False)
            bin_frames = [reliability_bin_counts(frame, n_bins=n_bins).assign(event_group=group)
                          for group, frame in zip(EVENT_GROUPS, frames) if len(frame)]
            pd.concat(bin_frames, ignore_index=True).to_csv(destination / 'group_reliability_bins.csv', index=False)
            for region in regions:
                tag = REGION_TAGS[region]
                for lead in LEAD_HOURS:
                    fig = group_reliability_comparison(probabilities, region, lead, n_bins=n_bins,
                        field_title=str(run['spec'].title))
                    _save_group_figure(fig, destination, f'reliability_comparison_{tag}_lead{lead // 24:02d}d')
        atomic_json_file(destination / 'comparison_settings.json', dict(status='complete', counts=counts,
            category_definition='observed Notebook 35 completed vortex screen',
            regions=verification_regions(tables['case_ranks']),
            probability_bins=n_bins, rank_bins=5, sources='saved scalar verification tables',
            weather_fields_retrieved=False, pv_source_attribution='separate analysis'))
        destinations.append(destination)
    return destinations
