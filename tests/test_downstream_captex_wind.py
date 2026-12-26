"""Upper-air diagnostics and official demonstration guardrails."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import captex_native_check as native, captex_upper as wind


EVIDENCE = Path(__file__).resolve().parents[1] / 'docs/validation/downstream/followup/captex4'


def test_face_decoupling_before_destagger_and_rotation():
    mu = np.array([[1., 2., 4.]]*3)
    mv = mu.T
    ug, vg, u, v = wind.unweight(np.ones_like(mu)*4, np.ones_like(mu)*8,
                                  mu, mv, np.ones_like(mu), np.ones_like(mu),
                                  np.ones((2, 2))*np.pi/2)
    np.testing.assert_allclose(ug, [[3., 1.5]]*2)
    np.testing.assert_allclose(vg, [[6., 6.], [3., 3.]])
    np.testing.assert_allclose(u, vg)
    np.testing.assert_allclose(v, -ug)


@pytest.mark.parametrize('bad', [np.nan, 0., -2.])
def test_reject_bad_mass_and_misalignment(bad):
    a = np.ones((3, 3))
    with pytest.raises(ValueError):
        wind.unweight(a, a, a*bad, a, a, a, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        wind.unweight(a[:2], a, a, a, a, a, np.zeros((2, 2)))


def test_up_station_bearing_and_missing():
    assert native.wind_fields(0., -9.) == '360/  9'
    assert native.wind_fields(-4., 0.) == ' 90/  4'
    assert native.wind_fields(0., 0.) == '  0/  0'
    with pytest.raises(ValueError):
        native.wind_fields(np.nan, 3.)


def test_demo_has_new_inputs_and_is_not_captex():
    d = json.loads((EVIDENCE/'receipt.json').read_bytes())
    met, puff, post = d['stages']
    assert met['output_sha256'] == puff['inputs']['CMET.DAT']
    assert puff['output_sha256'] == post['inputs']['CALPUFF.CON']
    assert all(not s['exit_code'] and s['bytes'] for s in d['stages'])
    assert sum(x['profiles'] for x in d['upper'].values()) == 90
    assert d['captex_runs'] == 0 and d['peak_so2_ug_m3'] == 36.221


def test_real_snapshots_are_diagnostic_only(tmp_path):
    with (EVIDENCE/'wind.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['release']) for r in rows] == list(wind.arl.RELEASES)
    assert len({r['frame_sha256'] for r in rows}) == 6
    assert all(int(r['vectors']) == 216*225*43 and r['readback'] == 'PASS' and
               r['status'] == 'DIAGNOSTIC_ONLY_NO_CALMET' for r in rows)
    if 'CAPTEX_WIND' in os.environ:
        for row in rows:
            n = int(row['release'])
            raw = (Path(os.environ['CAPTEX_WIND'])/f'release{n}.dat').read_bytes()
            assert wind.arl.sha(raw) == row['frame_sha256']
            result = wind.convert(raw, n, tmp_path/f'wind{n}.nc')
            assert {k: str(v) for k, v in result.items()} == row
