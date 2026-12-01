"""Optional third-area comparison; original two-area reports are read-only inputs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .weathernext_atlas import POLYGONS
from .ensemble_verification import (
    COMBINED_REGION, REGION_TAGS, VERIFICATION_DOMAIN, polygon_divergence,
    atomic_json_file, verification_regions,
)
from .verification_workflow import run_verification_fields, export_field_reports, export_field_reliability, verification_field_configs, consolidate_saved_verification
from .event_group_reports import export_event_group_comparisons


def plot_union_footprint():
    """Geometry preview on the nominal 0.25-degree grid; no weather data are read."""
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as PolygonPath
    west, east, south, north = VERIFICATION_DOMAIN
    lon = np.arange(west, east + .125, .25)
    lat = np.arange(south, north + .125, .25)
    x, y = np.meshgrid(lon, lat)
    points = np.column_stack((x.ravel(), y.ravel()))
    masks = [PolygonPath(vertices).contains_points(points).reshape(x.shape) for vertices in POLYGONS.values()]
    union = np.logical_or.reduce(masks)
    overlap = np.logical_and.reduce(masks)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.pcolormesh(lon, lat, np.ma.masked_where(~union, union), cmap='BuGn', vmin=0, vmax=1, shading='nearest', alpha=.55)
    for (name, vertices), color in zip(POLYGONS.items(), ('#14668c', '#bb5a23')):
        closed = [*vertices, vertices[0]]
        ax.plot(*zip(*closed), color=color, linewidth=2, label=name + ' boundary')
    ax.set(xlim=(west, east), ylim=(south, north), xlabel='Longitude (degrees east)', ylabel='Latitude (degrees north)',
           title='Combined union: every included grid cell contributes once')
    ax.legend(loc='upper left'); ax.grid(alpha=.15)
    fig.text(.12, .02, 'Green: union of the original shapes, not the whole map rectangle.\n'
        f'Nominal-grid cells: polygon {int(masks[0].sum())}; wedge {int(masks[1].sum())}; '
        f'overlap {int(overlap.sum())}; union {int(union.sum())}.', fontsize=9)
    fig.subplots_adjust(bottom=.16)
    return fig, dict(polygon_cells=int(masks[0].sum()), wedge_cells=int(masks[1].sum()),
                    overlap_cells=int(overlap.sum()), union_cells=int(union.sum()),
                    preview_grid_degrees=.25, weather_data_read=False)


def run_union_comparison(catalog, archive, output_dir, result_directory, configs, *,
                         build_missing=False, limit=2, job_runner=None, allow_era5t=False,
                         progress=print):
    """Reopen saved union results, or explicitly calculate a bounded trial.

    The source wind caches are region-independent and reused. Scalar means from
    the old polygons cannot reconstruct the union. New scalar checkpoints and
    CSV/PDF/PNG reports always live under a distinct spatial-union identity.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError('Union event limit must be a positive integer or None.')
    selected = catalog if limit is None else catalog.head(limit).copy()
    if selected.empty:
        raise ValueError('No events selected for the combined-area trial.')
    root = Path(result_directory) / 'with_combined_union'
    preview = dict(selected_events=len(selected), total_selected_events=len(catalog),
        event_limit=limit, build_missing=build_missing, output_directory=str(root),
        original_results_directory=str(result_directory), original_results_modified=False,
        regional_mean='cos(latitude)-weighted mean over logical OR of original masks; overlap once',
        thresholds='same prespecified exploratory field thresholds as the original run; no outcome tuning',
        forecast_input_cache=str(getattr(archive, 'input_cache_dir', '') or 'not configured'))
    progress(json.dumps(preview, indent=2))
    runs = []
    for item in verification_field_configs(configs):
        folder = root if item['id'] == 'divergence_925hpa' else root / 'fields' / item['id']
        required = [folder / name for name in ('case_ranks.csv', 'member_values.csv', 'era5_reference.csv', 'batch_status.csv', 'calculation_settings.json')]
        if not build_missing and not all(path.is_file() for path in required):
            progress(f"{item['id']}: union not calculated yet. Set BUILD_COMBINED_UNION=True to calculate only this new analysis.")
            continue
        runs.extend(run_verification_fields(selected, archive, output_dir, result_directory,
            [item['config'] | {'field': item['spec'].key}], saved_only=not build_missing,
            job_runner=job_runner, allow_era5t=allow_era5t, progress=progress, include_union=True))
    if runs:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json_file(root / 'union_trial_settings.json', preview)
    return runs, selected, preview


def export_union_comparison(runs, catalog, *, n_bins=5, method='Fixed bins'):
    """Three-area numeric/figure exports, without reading weather grids."""
    if not runs:
        return []
    for run in runs:
        if not run['settings'].get('spatial_union'):
            raise ValueError('Use a separate union analysis, not the original two-area folder.')
        ranks = run['tables']['case_ranks']
        if len(ranks) and COMBINED_REGION not in set(ranks.polygon):
            raise ValueError('The union is missing from these verification results.')
    export_field_reports(runs)
    folders = export_event_group_comparisons(runs, catalog, n_bins=n_bins)
    export_field_reliability(runs, n_bins=n_bins, method=method)
    if any(not run['tables']['member_values'].empty for run in runs):
        root = Path(runs[0]['directory'])
        if root.parent.name == 'fields':
            root = root.parent.parent
        _, workbook = consolidate_saved_verification([run['directory'] for run in runs], root / 'comparison')
        print('Three-region values in one Excel sheet:', workbook)
    for run in runs:
        folder = Path(run['directory'])
        ranks = run['tables']['case_ranks']
        if ranks.empty:
            continue
        rows = []
        for event in catalog.to_dict('records'):
            group = event['review_key']
            frame = ranks.loc[ranks.review_key.eq(group)]
            complete = frame.loc[frame.in_common_sample]
            rows.append(dict(review_key=group, event_number=int(event['event_number']),
                complete_three_area_sample=len(complete) == 3 * len(verification_regions(frame)),
                actual_rank_rows=len(frame), expected_rank_rows=9,
                event_count=1, area_count=3, lead_count=3))
        pd.DataFrame(rows).to_csv(folder / 'three_area_event_accounting.csv', index=False)
    return folders
