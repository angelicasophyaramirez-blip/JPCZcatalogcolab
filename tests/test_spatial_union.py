"""True union weights, independent cache profile, three-region diagnostics and references."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
import numpy as np
import pandas as pd
from pypdf import PdfReader
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jpcz_catalog import ensemble_verification as v, weathernext_atlas as a
from jpcz_catalog import spatial_union as u, verification_workflow as w
from jpcz_catalog import continuous_skill as s, climatology_reference as c
from jpcz_catalog import event_group_reports as g, corp_reliability as corp
from test_forecast_batch_workflow import synthetic_inputs
from test_continuous_skill import reference_inputs


def test_union_counts_overlap_once_and_is_not_mean_of_two_means():
    lat, lon = np.arange(33., 47.01, .25), np.arange(125., 145.01, .25)
    x, y = np.meshgrid(lon, lat)
    points = np.column_stack((x.ravel(), y.ravel()))
    masks = [PolygonPath(vertices).contains_points(points).reshape(x.shape) for vertices in a.POLYGONS.values()]
    overlap = masks[0] & masks[1]; union = masks[0] | masks[1]
    assert overlap.any() and (~union).any()
    values = np.where(overlap, 100., 0.)
    values[~union] = np.nan  # The map rectangle outside both polygons must not enter the mean.
    field = xr.DataArray(values, coords=dict(lat=lat, lon=lon), dims=('lat', 'lon'))
    original, original_counts = v.polygon_divergence(field)
    means, counts = v.polygon_divergence(field, include_union=True)
    assert counts[v.COMBINED_REGION] == sum(original_counts.values()) - int(overlap.sum())
    assert counts[v.COMBINED_REGION] == int(union.sum())
    for region in a.POLYGONS:
        assert means[region] == original[region] and counts[region] == original_counts[region]
    weights = np.cos(np.deg2rad(y[union]))
    assert means[v.COMBINED_REGION] == pytest.approx(np.average(values[union], weights=weights), rel=1e-14)
    assert means[v.COMBINED_REGION] != pytest.approx(np.mean(list(original.values())))
    stack = xr.concat([field, field * 2], dim=pd.Index(['a', 'b'], name='sample'))
    batch_means, _ = v.polygon_divergence(stack, include_union=True)
    np.testing.assert_allclose(batch_means[v.COMBINED_REGION], [means[v.COMBINED_REGION], means[v.COMBINED_REGION]*2])


def test_new_profile_preserves_original_csvs_and_reuses_wind_inputs(tmp_path, monkeypatch):
    catalog, archive, reference = synthetic_inputs()
    catalog['vortex_scan_status'] = 'complete'; catalog['vortex_classification'] = 'Vortex'; catalog['vortex_detected'] = True
    archive.input_cache_dir = tmp_path / 'shared_inputs'
    configs = [dict(field='divergence', level=925, threshold=-2., direction='less')]
    original_reader = v.open_verification_era5
    monkeypatch.setattr(v, 'open_verification_era5', lambda: reference)
    # Inject a bounded-job equivalent so the same payload path is exercised without cloud access.
    calls = []
    def runner(kind, payload):
        include_union = payload.get('include_union', False)
        calls.append((kind, include_union))
        spec = a.FieldSpec(**payload['spec'])
        if kind == 'reference':
            return v.era5_polygon_values(payload['valid_time'], reference, spec=spec, include_union=include_union)
        request = dict(payload['request'])
        request.update(init_time=pd.Timestamp(request['init_time']), valid_time=pd.Timestamp(request['valid_time']))
        return v.forecast_polygon_values(archive, request, spec=spec, include_union=include_union,
            group_cache=payload['group_cache'], progress=lambda _: None)
    base = tmp_path / 'catalog'
    original = w.run_verification_fields(catalog, archive, tmp_path, base, configs, job_runner=runner, progress=lambda _: None)
    before = {p: sha256(p.read_bytes()).hexdigest() for p in base.glob('*') if p.is_file()}
    input_paths = {p: p.stat().st_mtime_ns for p in archive.input_cache_dir.glob('*.nc')}
    assert len(input_paths) == 96
    default_identity = v.checkpoint_identity(archive)
    assert 'spatial_union' not in default_identity
    assert v.checkpoint_identity(archive, include_union=True)['spatial_union']['overlap_counted_once']
    original_loader = a.compact_source_load
    def no_source_decode(ds):
        import dask.array as da
        if 'sample' in ds.dims:
            assert not any(isinstance(ds[name].data, da.Array) for name in ds.data_vars), 'Reread cached forecast source'
        return original_loader(ds)
    original_run = archive.run
    def chunked(init):
        store, ds = original_run(init)
        return store, ds.chunk({'sample': 4})
    archive.run = chunked
    monkeypatch.setattr(a, 'compact_source_load', no_source_decode)
    runs, selected, _ = u.run_union_comparison(catalog, archive, tmp_path, base, configs,
        build_missing=True, limit=None, job_runner=runner, progress=lambda _: None)
    assert len(runs) == 1 and runs[0]['directory'] == base / 'with_combined_union'
    ranks = runs[0]['tables']['case_ranks']
    assert len(ranks) == 9 and ranks.in_common_sample.all()
    assert set(ranks.polygon) == {*a.POLYGONS, v.COMBINED_REGION}
    assert runs[0]['tables']['member_values'].groupby(['polygon', 'lead_hours']).member.nunique().eq(64).all()
    assert all(sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in input_paths.items())
    original_values = original[0]['tables']['case_ranks'].sort_values(['polygon', 'lead_hours'])
    kept_values = ranks.loc[ranks.polygon.isin(a.POLYGONS)].sort_values(['polygon', 'lead_hours'])
    np.testing.assert_array_equal(original_values.era5_value, kept_values.era5_value)
    np.testing.assert_array_equal(original_values.era5_rank, kept_values.era5_rank)
    assert any(flag for kind, flag in calls if kind == 'reference')
    assert any(flag for kind, flag in calls if kind == 'forecast')
    # A saved-only replot must never invoke a weather job or archive run.
    def forbidden(*args, **kwargs): pytest.fail('Weather access in saved-only union mode')
    archive.run = forbidden
    reused, _, _ = u.run_union_comparison(catalog, archive, tmp_path, base, configs,
        build_missing=False, limit=None, job_runner=forbidden, progress=lambda _: None)
    pd.testing.assert_frame_equal(reused[0]['tables']['case_ranks'].fillna(''), ranks.fillna(''), check_dtype=False)
    counts = v.rank_histogram_counts(ranks)
    assert counts.groupby(['polygon', 'lead_days']).case_count.sum().eq(1).all()
    assert len(counts) == 45  # 3 regions x 3 leads x 5 groups, still ONE event.
    # Full reporting must use only these saved scalars, including the third area.
    folders = u.export_union_comparison(reused, selected)
    assert (folders[0] / 'reliability_comparison_combined_union_lead01d.pdf').is_file()
    workbook = runs[0]['directory'] / 'comparison/all_verification_values.xlsx'
    book = pd.ExcelFile(workbook)
    assert book.sheet_names == ['All values']
    combined_values = book.parse('All values')
    assert set(combined_values.polygon) == {*a.POLYGONS, v.COMBINED_REGION}
    assert all(sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())


def three_region_tables():
    from test_event_group_updates import category_tables
    tables = category_tables()
    for name in ('case_ranks', 'member_values'):
        frame = tables[name]
        extra = frame.loc[frame.polygon.eq('JPCZ polygon')].copy()
        extra['polygon'] = v.COMBINED_REGION
        tables[name] = pd.concat([frame, extra], ignore_index=True)
    return tables


def test_all_diagnostics_include_the_third_region_and_same_event_counts(tmp_path):
    tables = three_region_tables()
    ranks = tables['case_ranks']
    fig = v.plot_rank_histograms(ranks); assert len(fig.axes) == 9; plt.close(fig)
    scores = v.continuous_ranked_scores(tables)
    assert len(scores) == 27 and scores.review_key.nunique() == 3
    assert len(s.validate_saved_case_scores(scores)) == 27
    fig = v.plot_crps_summary(scores); assert len(fig.axes) == 6; plt.close(fig)
    fig = s.plot_event_crps(scores, 'event-1'); assert len(fig.axes) == 3; plt.close(fig)
    fig = s.plot_all_event_crps(scores); assert len(fig.axes) == 4; plt.close(fig)
    fig, summary = g.group_rank_comparison(tables); assert len(fig.axes) == 9; plt.close(fig)
    assert v.COMBINED_REGION in set(summary.polygon)
    fig, _, summary = g.group_crps_comparison(tables); assert len(fig.axes) == 6; plt.close(fig)
    assert v.COMBINED_REGION in set(summary.polygon)
    probabilities = v.reliability_probabilities(tables['member_values'], ranks,
        {region: -1. for region in v.verification_regions(ranks)})
    bins = v.reliability_bin_counts(probabilities, n_bins=5)
    assert bins.groupby(['polygon', 'lead_days']).case_count.sum().eq(3).all()
    fig = v.plot_reliability_diagrams(probabilities, region=v.COMBINED_REGION, lead_hours=24, n_bins=5)
    assert v.COMBINED_REGION in fig.axes[0].get_title(); plt.close(fig)
    fig = v.plot_forecast_probability_counts(probabilities); assert len(fig.axes) == 9; plt.close(fig)
    points, _, stats = corp.corp_calibration_tables(probabilities)
    fig = corp.plot_corp_forecast_counts(points); assert len(fig.axes) == 9; plt.close(fig)
    fig = corp.plot_corp_reliability(points, stats, region=v.COMBINED_REGION, lead_hours=24)
    assert any(v.COMBINED_REGION in text.get_text() for text in fig.texts); plt.close(fig)
    v.export_reliability(tables, tmp_path, {region: -1. for region in v.verification_regions(ranks)}, n_bins=5)
    assert (tmp_path / 'reliability_combined_union_lead01d.pdf').is_file()
    assert v.COMBINED_REGION in PdfReader(tmp_path / 'reliability_combined_union_lead01d.pdf').pages[0].extract_text()


def test_union_reference_cannot_use_old_means_and_scores_match_new_region(tmp_path):
    schedule, original_calculation, _, _, _ = reference_inputs(tmp_path)
    calculation = dict(original_calculation, spatial_union=v.spatial_union_settings())
    definition, _ = c.climatology_definition(schedule, calculation,
        kind='Historical JPCZ cases', start='2000-01-01', end='2022-01-01')
    calls = []
    def job(kind, payload):
        assert payload['include_union'] is True and payload['allow_era5t'] is False
        calls.append(payload['valid_time'])
        return dict(valid_time=payload['valid_time'], source_store=v.ERA5_STORE, reference_product='ERA5',
            values={region: (-2. if '2001' in payload['valid_time'] else 0.) for region in v.verification_regions(include_union=True)})
    folder = tmp_path / 'union_reference'
    state = c.build_saved_climatology(schedule, folder, definition, v.DIVERGENCE_SPEC,
        job_runner=job, download_missing=True, limit=None, progress=lambda _: None)
    assert state['complete'] and len(calls) == 2
    reference = pd.read_csv(folder / 'reference_values.csv')
    assert len(reference) == 6 and v.COMBINED_REGION in set(reference.polygon)
    scores = v.continuous_ranked_scores(three_region_tables())
    cases, summary = s.matched_climatology_skill(scores, reference, state, calculation)
    assert len(cases) == 27 and len(summary) == 9 and summary.cases.eq(3).all()
    state, _, _ = s.export_crpss_report(scores, folder, tmp_path / 'skill', calculation)
    assert state['status'] == 'complete'
    assert v.COMBINED_REGION in PdfReader(tmp_path / 'skill/crpss_summary.pdf').pages[0].extract_text()
    settings = json.loads((folder / 'reference_settings.json').read_text())
    with pytest.raises(ValueError, match='both polygons'):
        s.matched_climatology_skill(scores, reference.loc[reference.polygon.ne(v.COMBINED_REGION)], settings, calculation)
    with pytest.raises(ValueError, match='spatial_union'):
        s.matched_climatology_skill(scores, reference, settings, original_calculation)


def test_preview_does_not_create_results_or_read_weather(tmp_path):
    catalog, archive, _ = synthetic_inputs()
    archive.run = lambda *args: pytest.fail('Archive touched during preview')
    runs, selected, preview = u.run_union_comparison(catalog, archive, tmp_path, tmp_path / 'catalog',
        [dict(field='divergence', level=925, threshold=-2)], progress=lambda _: None)
    assert not runs and len(selected) == 1 and not preview['original_results_modified']
    assert not (tmp_path / 'catalog').exists()
    fig, geometry = u.plot_union_footprint()
    assert geometry['union_cells'] == geometry['polygon_cells'] + geometry['wedge_cells'] - geometry['overlap_cells']
    assert not geometry['weather_data_read']; plt.close(fig)


def test_embedded_union_preview_cells_need_no_weather_or_original_batch(tmp_path):
    import nbformat
    notebook = nbformat.read(ROOT / 'notebooks/37_weathernext2_ensemble_verification.ipynb', as_version=4)
    namespace = {'__name__': '__main__'}
    for cell in notebook.cells:
        if cell.cell_type == 'code' and cell.source.startswith(('# @title 3b', '# @title 3c')):
            exec(compile(cell.source, 'notebook37_helpers', 'exec'), namespace)
    catalog, archive, _ = synthetic_inputs()
    archive.run = lambda *args: pytest.fail('Preview read weather')
    namespace.update(selected=catalog, archive=archive, OUTPUT_DIR=tmp_path,
        base_result_directory=tmp_path/'catalog', VERIFY_FIELDS=[dict(field='divergence',level=925,threshold=-2)],
        ALLOW_ERA5T=False, display=lambda *args: None)
    code = next(cell.source for cell in notebook.cells if cell.cell_type == 'code' and cell.source.startswith('# @title 8a'))
    assert 'BUILD_COMBINED_UNION = False' in code and 'COMBINED_EVENT_LIMIT = None' in code
    exec(compile(code, 'union_preview', 'exec'), namespace)
    assert namespace['union_field_runs'] == []
    reference_code = next(cell.source for cell in notebook.cells if cell.cell_type == 'code' and cell.source.startswith('# @title 8b'))
    assert 'RUN_COMBINED_CRPSS = True' in reference_code
    exec(compile(reference_code.replace('RUN_COMBINED_CRPSS = True', 'RUN_COMBINED_CRPSS = False'), 'union_reference_preview', 'exec'), namespace)
    assert not (tmp_path / 'catalog').exists()


def test_reference_reuses_other_matching_drive_folders_before_weather(tmp_path):
    schedule, original, _, _, _ = reference_inputs(tmp_path)
    calculation = dict(original, spatial_union=v.spatial_union_settings())
    definition, _ = c.climatology_definition(schedule, calculation,
        kind='Historical JPCZ cases', start='2000-01-01', end='2022-01-01')
    def job(kind, payload):
        return dict(valid_time=payload['valid_time'], source_store=v.ERA5_STORE, reference_product='ERA5',
            values={region: -1. for region in v.verification_regions(include_union=True)})
    old = tmp_path/'climatology'/'earlier_matching_reference'
    c.build_saved_climatology(schedule, old, definition, v.DIVERGENCE_SPEC,
        job_runner=job, download_missing=True, limit=None, progress=lambda _: None)
    incompatible = tmp_path/'climatology'/'two_regions'
    incompatible.mkdir()
    original_definition, _ = c.climatology_definition(schedule, original,
        kind='Historical JPCZ cases', start='2000-01-01', end='2022-01-01')
    (incompatible/'reference_settings.json').write_text(json.dumps(original_definition))
    # Target overlap may be reused even when the historical sampling dates change.
    new_definition, _ = c.climatology_definition(schedule, calculation,
        kind='Historical JPCZ cases', start='1999-01-01', end='2022-01-01')
    sources, audit = c.compatible_reference_folders(tmp_path, new_definition)
    assert sources == [old] and audit.compatible.sum() == 1
    state = c.build_saved_climatology(schedule, tmp_path/'climatology'/'new', new_definition,
        v.DIVERGENCE_SPEC, job_runner=lambda *a: pytest.fail('Already saved ERA5 target retrieved again'),
        download_missing=True, limit=None, reusable_reference_folders=[*sources, incompatible], progress=lambda _: None)
    assert state['complete'] and state['completed_targets'] == len(schedule)
    assert set(pd.read_csv(tmp_path/'climatology'/'new'/'reference_status.csv').status) == {'cached'}


def test_embedded_union_reference_saved_default_and_opt_in_build(tmp_path):
    import nbformat
    notebook = nbformat.read(ROOT/'notebooks/37_weathernext2_ensemble_verification.ipynb', as_version=4)
    namespace = {'__name__': '__main__'}
    for cell in notebook.cells:
        if cell.cell_type == 'code' and cell.source.startswith(('# @title 3b', '# @title 3c')):
            exec(compile(cell.source, 'notebook37_helpers', 'exec'), namespace)
    _, archive, _ = synthetic_inputs()
    _, calculation, _, _, _ = reference_inputs(tmp_path)
    calculation['spatial_union'] = v.spatial_union_settings()
    destination = tmp_path/'catalog'/'with_combined_union'; destination.mkdir(parents=True)
    v.continuous_ranked_scores(three_region_tables()).to_csv(destination/'crps_cases.csv', index=False)
    calls = []
    def job(kind, payload):
        assert kind == 'reference' and payload['include_union'] and not payload['allow_era5t']
        calls.append(payload['valid_time'])
        return dict(valid_time=payload['valid_time'], source_store=v.ERA5_STORE, reference_product='ERA5',
            values={region: -1. for region in v.verification_regions(include_union=True)})
    namespace.update(OUTPUT_DIR=tmp_path, CATALOG_PATH=tmp_path/'catalog.csv', archive=archive,
        union_field_runs=[dict(id='divergence_925hpa', directory=destination,
            settings=calculation, spec=v.DIVERGENCE_SPEC)],
        make_forecast_job_runner=lambda archive: job, display=lambda *a: None,
        display_saved_verification_image=lambda *a, **k: None)
    code = next(cell.source for cell in notebook.cells if cell.cell_type == 'code' and cell.source.startswith('# @title 8b'))
    namespace['make_forecast_job_runner'] = lambda *a: pytest.fail('Saved-only cell created a weather worker')
    archive.run = lambda *a: pytest.fail('Saved-only cell accessed WN2')
    namespace['open_verification_era5'] = lambda *a: pytest.fail('Saved-only cell opened ERA5')
    assert 'BUILD_COMBINED_REFERENCE = False' in code
    exec(compile(code, 'union_reference_saved_missing', 'exec'), namespace)
    assert not calls and namespace['_status']['completed_targets'] == 0
    assert not (destination/'crpss'/'crpss_summary.csv').exists()
    namespace['make_forecast_job_runner'] = lambda archive: job
    opt_in = code.replace('BUILD_COMBINED_REFERENCE = False', 'BUILD_COMBINED_REFERENCE = True')
    exec(compile(opt_in, 'union_reference_full_run', 'exec'), namespace)
    assert len(calls) == 2
    summary = pd.read_csv(destination/'crpss'/'crpss_summary.csv')
    assert len(summary) == 9 and v.COMBINED_REGION in set(summary.polygon)
    # Simulate a restart: 8b reopens the saved union tables without running 8a.
    tables = three_region_tables()
    for name, frame in tables.items(): frame.to_csv(destination/f'{name}.csv', index=False)
    pd.DataFrame(columns=['review_key']).to_csv(destination/'era5_reference.csv', index=False)
    pd.DataFrame(columns=['review_key', 'lead_hours']).to_csv(destination/'batch_status.csv', index=False)
    (destination/'calculation_settings.json').write_text(json.dumps(calculation))
    selected = tables['case_ranks'].drop_duplicates('review_key').copy()
    namespace.update(selected=selected, base_result_directory=tmp_path/'catalog',
        VERIFY_FIELDS=[dict(field='divergence', level=925, threshold=-2)])
    namespace.pop('union_field_runs')
    archive.run = lambda *a: pytest.fail('Saved union reload accessed forecast archive')
    namespace['make_forecast_job_runner'] = lambda *a: pytest.fail('Saved-only resumed cell created a worker')
    exec(compile(code, 'union_reference_resume', 'exec'), namespace)
