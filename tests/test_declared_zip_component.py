"""A compound native component is a byte resource, not only its flat members."""
import io
import json
from pathlib import Path
import zipfile

import pytest
from ecodata.desktop.scan import Scanner
from ecodata.desktop import service

EX = Path(__file__).resolve().parents[1]/'examples/ai_round1/swat_plus/aquifer'

@pytest.mark.parametrize('nested',[True,False])
def test_desktop_preserves_declared_compound_zip_bytes(tmp_path,nested):
    source=tmp_path/'input';source.mkdir()
    recipe=json.dumps(dict(schema='ecodata.model-task.v1',model_id='swat_plus',
        input='aquifers.zip',operation='aquifer_parameters',
        configuration=json.loads((EX/'config_official.json').read_text())))
    compound=(EX/'A_official_decoded_bundle.zip').read_bytes()
    if nested:
        with zipfile.ZipFile(source/'upload.zip','w') as z:
            z.writestr('domain/request.json',recipe);z.writestr('domain/aquifers.zip',compound)
    else:
        (source/'request.json').write_text(recipe);(source/'aquifers.zip').write_bytes(compound)
    scan,_=Scanner().scan(source)
    result=service.run_original_workbench(scan,'swat_plus',tmp_path/'result',declared_only=True)
    assert result['manifest']['status']=='COMPONENT_EXPORTED'
    with zipfile.ZipFile(result['original_archive']) as archive:
        rows=archive.read('components/aquifer.aqu').decode().splitlines()[2:]
        assert len(rows)==21 and rows[0].split()[:3]==['1','aqu011','initaqu1']
