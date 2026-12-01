"""Observed categories, preserved regions, saved-only comparisons and batched PV."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jpcz_catalog import weathernext_atlas as a
from jpcz_catalog import ensemble_verification as v
from jpcz_catalog import event_group_reports as g
from jpcz_catalog import figure_report as f
from jpcz_catalog import verification_workflow as w
from jpcz_catalog import continuous_skill as s
from test_reliability import fixtures
from test_weathernext_atlas import diagnostic_volume
from test_continuous_skill import reference_inputs, scores
from test_figure_report import fixtures as figure_fixtures, catalog as figure_catalog


def category_tables():
    members, ranks = fixtures()
    for frame in (members, ranks):
        frame['vortex_scan_status'] = np.where(frame.event_number.eq(3), 'failed', 'complete')
        frame['vortex_classification'] = frame.event_number.map({1: 'Vortex', 2: 'Non-vortex', 3: 'Vortex status unavailable'})
    ranks['era5_rank'] = ranks.event_number.map({1: 1, 2: 33, 3: 65})
    ranks['below_member_min'] = ranks.era5_rank.eq(1)
    ranks['above_member_max'] = ranks.era5_rank.eq(65)
    ranks['init_time_utc'] = [v.iso_utc(pd.Timestamp(r.valid_time_utc) - pd.Timedelta(hours=r.lead_hours)) for r in ranks.itertuples()]
    return dict(member_values=members, case_ranks=ranks)


def test_group_comparisons_use_one_event_per_group_and_preserve_regions(tmp_path):
    tables = category_tables()
    original = {key: frame.copy(deep=True) for key, frame in tables.items()}
    run = dict(tables=tables, directory=tmp_path, spec=a.FIELD_PRESETS['divergence'], config=dict(threshold=-1, direction='less'))
    destinations = g.export_event_group_comparisons([run])
    folder = destinations[0]
    counts = pd.read_csv(folder / 'event_category_counts.csv')
    assert list(counts.event_group) == ['Vortex', 'Non-vortex', 'Unknown']
    assert counts.usable_events.tolist() == [1, 1, 1]
    bins = pd.read_csv(folder / 'group_reliability_bins.csv')
    assert set(bins.polygon) == set(a.POLYGONS)
    assert bins.groupby(['event_group', 'polygon', 'lead_days']).case_count.sum().eq(1).all()
    ranks = pd.read_csv(folder / 'rank_comparison_counts.csv')
    assert ranks.groupby(['event_group', 'polygon', 'lead_days']).percent_of_group.sum().eq(100).all()
    assert (folder / 'reliability_comparison_jpcz_polygon_lead01d.pdf').is_file()
    assert 'Vortex versus non-vortex' in PdfReader(folder / 'crps_comparison.pdf').pages[0].extract_text()
    for key in original:
        pd.testing.assert_frame_equal(tables[key], original[key])


def test_catalog_audit_retains_unretrieved_events_and_unknown_screens():
    tables = category_tables()
    catalog = tables['case_ranks'].drop_duplicates('review_key').copy()
    extra = catalog.iloc[0].to_dict()
    extra.update(event_number=4, review_key='not-retrieved', vortex_scan_status='not_scanned', vortex_classification='Non-vortex')
    catalog = pd.concat([catalog, pd.DataFrame([extra])], ignore_index=True)
    audit = g.group_event_accounting(tables, catalog)
    assert len(audit) == 4
    fourth = audit.loc[audit.event_number.eq(4)].iloc[0]
    assert fourth.event_group == 'Unknown' and not fourth.used_in_common_sample


def test_pv_native_member_group_matches_individual_and_era5_stencil(tmp_path, monkeypatch):
    spec = replace(a.FIELD_PRESETS['ertel_pv'], level=925)
    volume = diagnostic_volume()
    members = []
    for index in range(64):
        member = volume.copy(deep=True)
        member['temperature'] = member.temperature * (1 + index / 1000)
        member.temperature.attrs['units'] = 'K'
        members.append(member)
    data = xr.concat(members, dim=pd.Index([str(i) for i in range(64)], name='sample'))
    init, target = pd.Timestamp('2023-01-22'), pd.Timestamp('2023-01-23')
    data = data.expand_dims(time=pd.to_timedelta([24], unit='h')).assign_coords(init_time=init, datetime=('time', [target]))
    class Archive:
        root = 'synthetic'; overrides = {}
        def run(self, value):
            assert a.utc_naive(value) == init
            return 'synthetic/pv', data
    request = dict(init_time=init, valid_time=target, lead_hours=24, lead_days=1)
    original = a.compact_source_load
    blocks = []
    def bounded(ds):
        if 'sample' in ds.dims:
            blocks.append(ds.sizes['sample'])
            assert ds.sizes['sample'] <= 4
        return original(ds)
    monkeypatch.setattr(a, 'compact_source_load', bounded)
    monkeypatch.setattr(v, 'compact_source_load', bounded)
    result = v.forecast_polygon_values(Archive(), request, spec=spec, group_cache=tmp_path, progress=lambda _: None)
    assert len(result['members']) == 64 and max(blocks) == 4
    assert len(list(tmp_path.glob('group_*.json'))) == 16
    expected = a.derive_field(members[17], spec, v.VERIFICATION_DOMAIN).value
    expected_means, _ = v.polygon_divergence(expected)
    for region in a.POLYGONS:
        assert result['values'][region][17] == pytest.approx(expected_means[region], rel=1e-12)
    # Extra ERA5 levels contain deliberately wrong values; matched WN2 levels must win.
    era5 = members[17].reindex(level=[850, 900, 925, 950, 1000], fill_value=9999)
    era5 = era5.rename({'lat': 'latitude', 'lon': 'longitude'}).expand_dims(time=[target])
    era5 = era5.isel(latitude=slice(None, None, -1))
    reference = v.era5_polygon_values(target, era5, spec=spec)
    for region in a.POLYGONS:
        assert reference['values'][region] == pytest.approx(expected_means[region], rel=1e-12)
    assert v.checkpoint_identity(Archive(), spec)['diagnostic']['pressure_stencil_hpa'] == [850, 925, 1000]
    monkeypatch.setattr(v, 'derive_field', lambda *args: pytest.fail('Recomputed saved PV member group'))
    reused = v.forecast_polygon_values(Archive(), request, spec=spec, group_cache=tmp_path, progress=lambda _: None)
    assert reused == result
    assert w.verification_field_configs([dict(field='ertel_pv', level=500)]) [0]['spec'].units == 'PVU'


def test_skill_subgroups_use_same_frozen_reference_and_ratio_of_means(tmp_path):
    from jpcz_catalog import climatology_reference as c
    schedule, calculation, definition, _, job = reference_inputs(tmp_path)
    c.build_saved_climatology(schedule, tmp_path / 'ref', definition, v.DIVERGENCE_SPEC,
        job_runner=job, download_missing=True, limit=None, progress=lambda _: None)
    values = scores()
    values['vortex_scan_status'] = values.event_number.map({1: 'complete', 2: 'complete', 3: 'failed'})
    values['vortex_classification'] = values.event_number.map({1: 'Vortex', 2: 'Non-vortex', 3: 'Non-vortex'})
    for group, event in [('Vortex', 1), ('Non-vortex', 2), ('Unknown', 3)]:
        state, paired, summary = s.export_crpss_report(values, tmp_path / 'ref', tmp_path / group, calculation, group=group)
        assert state['group'] == group and state['status'] == 'complete'
        assert paired.event_number.eq(event).all() and summary.cases.eq(1).all()
        np.testing.assert_allclose(summary.crpss_percent, 100 * (1-summary.mean_model_crps/summary.mean_reference_crps))


def test_report_catalog_uses_active_event_labels_and_category_pdf(tmp_path):
    era, wn = figure_fixtures(tmp_path)
    catalog = figure_catalog()
    path = tmp_path / 'catalog.csv'; catalog.to_csv(path, index=False)
    signature = 'a' * 16
    folder = era / 'vortex_screen' / signature; folder.mkdir(parents=True)
    (folder.parent / 'active_screen.json').write_text(json.dumps(dict(signature=signature)))
    for index, row in catalog.iterrows():
        key = '|'.join(pd.Timestamp(row[n]).isoformat() for n in f.DATES)
        filename = 'event_' + hashlib.sha256(key.encode()).hexdigest()[:20] + '.json'
        (folder / filename).write_text(json.dumps(dict(status='complete', review_key=key, signature=signature, vortex_detected=bool(index))))
    loaded = f.load_report_catalog(path, era, refresh_labels=a.refresh_vortex_labels)
    assert loaded.event_group.tolist() == ['Non-vortex', 'Vortex']
    assets, _ = f.scan_saved_figures(era, wn)
    events, chosen = f.prepare_report_inventory(loaded, assets, order_by_group=True)
    assert events.event_number.tolist() == [277, 276]
    _, _, summary = f.build_figure_report(events, chosen, tmp_path / 'report', split_by_group=True, progress=lambda _: None)
    assert set(summary['category_pdfs']) == {'Vortex', 'Non-vortex'}
    assert len(PdfReader(summary['category_pdfs']['Vortex']).pages) == 2
    assert 'Vortex | Peak' in PdfReader(summary['category_pdfs']['Vortex']).pages[0].extract_text()
    only, _ = f.prepare_report_inventory(loaded, assets, event_groups=['Non-vortex'])
    assert only.event_number.tolist() == [276]


def test_group_selector_preserves_numbers_without_weather_reads(tmp_path):
    from test_weathernext_atlas import row as row_fixture, FakeArchive
    row = row_fixture.__wrapped__()
    frame = pd.DataFrame([dict(row, event_number=1, vortex_scan_status='complete', vortex_detected=True),
                          dict(row, event_number=2, review_key='second', vortex_scan_status='complete', vortex_detected=False),
                          dict(row, event_number=3, review_key='third', vortex_scan_status='not_scanned', vortex_detected=False)])
    browser = a.WeatherNextBrowser(frame, FakeArchive(), tmp_path / 'out', tmp_path / 'refs')
    browser.event_group.value = 'Non-vortex'
    assert len(browser.event.options) == 1 and browser.event.options[0][0].startswith('Event 2 ')
    browser.event_group.value = 'Unknown'
    assert len(browser.event.options) == 1 and browser.event.options[0][0].endswith('Unknown vortex association')
