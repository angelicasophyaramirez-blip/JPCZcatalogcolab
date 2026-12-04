"""A notebook must not reference an unpublished/untracked worker bundle."""
import ast
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile
import json
import sys
from urllib.error import HTTPError

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


@pytest.mark.parametrize('name',['36_weathernext2_jpcz_forecast_atlas.ipynb','37_weathernext2_ensemble_verification.ipynb'])
def test_referenced_worker_bundle_is_versioned_and_checksum_matches(name):
    notebook=json.loads((ROOT/'notebooks'/name).read_text())
    values={}
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                if node.targets[0].id in ('FORECAST_WORKER_URL','FORECAST_WORKER_SHA256'):
                    values[node.targets[0].id]=ast.literal_eval(node.value)
    relative='notebooks/support/'+values['FORECAST_WORKER_URL'].rsplit('/',1)[-1]
    path=ROOT/relative
    assert path.is_file(),f'Missing worker asset: {relative}'
    tracked=subprocess.run(['git','ls-files','--error-unmatch',relative],cwd=ROOT,capture_output=True,text=True)
    assert tracked.returncode==0,f'Worker ZIP must be committed with its notebook: {relative}'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==values['FORECAST_WORKER_SHA256']
    with ZipFile(path) as bundle:
        assert bundle.testzip() is None
        for file in bundle.namelist():
            if file.endswith('.py'):ast.parse(bundle.read(file).decode())


def test_helper_404_is_not_misreported_as_missing_weather(tmp_path,monkeypatch):
    from jpcz_catalog import forecast_batch_runtime as r
    monkeypatch.setattr(r.tempfile,'gettempdir',lambda:str(tmp_path))
    def missing(*args,**kwargs):raise HTTPError('https://example.invalid/worker.zip',404,'Not Found',{},None)
    monkeypatch.setattr(r,'urlopen',missing)
    with pytest.raises(RuntimeError,match='not evidence that WN2 forecasts are missing'):
        r.prepare_forecast_worker('test_digest','https://example.invalid/worker.zip')


def test_already_distributed_notebook_worker_remains_versioned():
    # 085f7313 notebooks are already open in users' runtimes. Repair their exact URL too.
    relative='notebooks/support/forecast_worker_525c1a935c34261a.zip'
    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()=='525c1a935c34261af990ec8078c7ebfa81f9ab0d85f852be56a110362d4ef5c4'
    assert subprocess.run(['git','ls-files','--error-unmatch',relative],cwd=ROOT,capture_output=True).returncode==0


def test_missing_helper_stops_batch_before_weather_is_marked_missing(tmp_path):
    from jpcz_catalog.ensemble_verification import run_ensemble_verification
    from test_forecast_batch_workflow import synthetic_inputs
    catalog,archive,_=synthetic_inputs()
    class Runner:
        def prepare(self):raise RuntimeError('Notebook helper deployment failure')
        def __call__(self,*args,**kwargs):pytest.fail('Weather job was attempted after a helper setup failure')
    with pytest.raises(RuntimeError,match='helper deployment failure'):
        run_ensemble_verification(catalog,archive,tmp_path,job_runner=Runner(),progress=lambda _:None)
    assert not list(tmp_path.rglob('*.json'))
