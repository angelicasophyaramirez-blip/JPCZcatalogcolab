"""Saved exports merge/download without access to any weather reader."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pypdf import PdfReader
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog.verification_collection import collect_saved_verification


def test_collection_preserves_source_pages_and_tables_without_duplicates(tmp_path):
    root = tmp_path/'catalog'
    for relative, label in [('event_conditioned/vortex', 'Original vortex'),
                            ('with_combined_union/event_group_comparison', 'Combined union')]:
        folder = root/relative; folder.mkdir(parents=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([1, 5, 10], [.2, .4, 1.]); ax.set_title(label)
        fig.savefig(folder/'summary.pdf'); fig.savefig(folder/'summary.png'); plt.close(fig)
        (folder/'values.csv').write_text('event,value\n1,0.2\n')
    events = root/'case_scores'; events.mkdir()
    (events/'single_event.csv').write_text('not part of summary collection')
    (root/'checkpoints').mkdir(); (root/'checkpoints'/'large.json').write_text('{}')
    before = {path: sha256(path.read_bytes()).hexdigest() for path in root.rglob('*') if path.is_file()}
    result = collect_saved_verification(root, tmp_path/'collection')
    assert result['saved_files'] == 6 and result['pdf_pages'] == 2 and result['pdf_errors'] == 0
    assert not result['weather_retrieved'] and not result['scores_recalculated']
    merged = PdfReader(result['pdf'])
    assert 'Original vortex' in merged.pages[0].extract_text()
    assert 'Combined union' in merged.pages[1].extract_text()
    assert len(merged.outline) == 2
    with ZipFile(result['zip']) as bundle:
        assert len(bundle.namelist()) == 8
        assert all('checkpoints' not in path and 'case_scores' not in path for path in bundle.namelist())
    with result['index'].open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r['first_page'] for r in rows if r['status'] == 'included_in_pdf'] == ['1', '2']
    collect_saved_verification(root, tmp_path/'collection')
    assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())
    with pytest.raises(ValueError, match='outside'):
        collect_saved_verification(root, root/'nested_output')


def test_corrupt_pdf_is_audited_and_original_stays_in_zip(tmp_path):
    root = tmp_path/'catalog'; root.mkdir()
    (root/'broken.pdf').write_bytes(b'not a PDF')
    result = collect_saved_verification(root, tmp_path/'collection')
    assert result['pdf'] is None and result['pdf_errors'] == 1
    with ZipFile(result['zip']) as bundle:
        assert bundle.read('saved_outputs/broken.pdf') == b'not a PDF'
