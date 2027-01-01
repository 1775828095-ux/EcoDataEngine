"""Time, layer, layout and scale checks for the pinned seasonal EQUATES objects."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pytest
from ecodata.models import cmaq7_restart as ic


@pytest.mark.parametrize("sdate,action,hours", [(2018002,"spin_up_required",312),
    (2018015,"time_match_only",0), (2018016,"reject_future",-24)])
def test_timestamp(sdate, action, hours):
    target = datetime(2018,1,15,tzinfo=timezone.utc)
    flags = np.tile([sdate,0],(1,224,1))
    result = ic.window(sdate,0,flags,target)
    assert (result["action"],result["offset_hours"]) == (action,hours)
    flags[0,-1,1] = 10000
    with pytest.raises(ValueError, match="TFLAG"):
        ic.window(sdate,0,flags,target)


def test_layer_is_big_endian_ppmv():
    values = np.full(ic.ROWS*ic.COLS, .05, dtype=">f4")
    assert np.allclose(ic.ozone(values.tobytes()), 50)
    with pytest.raises(ValueError,match="Incomplete"):
        ic.ozone(values[:-1].tobytes())
    values[-1] = -9.e36
    with pytest.raises(ValueError,match="Invalid"):
        ic.ozone(values.tobytes())


def test_real_inventory_and_partial_read_boundary(tmp_path):
    path = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/cmaq7/restart.json"
    data = json.loads(path.read_text(encoding="utf8"))
    rows = data["records"]
    assert data["diagnostic_only"] and data["grid"] == ic.GRID
    assert {r["object_id"] for r in rows} == set(ic.OBJECTS.values())
    assert len({r["surface_sha256"] for r in rows}) == 8
    assert sum(r["offset_hours"]==312 for r in rows) == 4
    assert sum(r["action"]=="reject_future" for r in rows) == 4
    for r in rows:
        assert r["surface_cells"] == 137241 and not r["full_file_present"]
        assert 0 <= r["min_ppbv"] <= r["mean_ppbv"] <= r["max_ppbv"]
    (tmp_path/rows[0]["file"]).write_bytes(b"CDF")
    with pytest.raises(ValueError,match="Incomplete"):
        ic.check(tmp_path,"20180101")

def test_export_diagnostic_uses_internal_clock(tmp_path):
    import xarray as xr
    layers = [np.full((ic.ROWS,ic.COLS),.25,dtype=float)]
    stamps = [{"start_utc":"2018-01-02T00:00:00+00:00"}]
    path = tmp_path/"surface.nc"
    ic.export_surface(path,stamps,layers)
    with xr.open_dataset(path) as ds:
        np.testing.assert_array_equal(ds.O3[0], layers[0])
        assert ds.time.values[0] == np.datetime64("2018-01-02")
        assert ds.O3.units == "ppbv" and ds.timezone == "UTC"
        assert ds.x[0].item() == ic.GRID["XORIG"] + 6000
    with pytest.raises(FileExistsError):
        ic.export_surface(path,stamps,layers)
    with pytest.raises(ValueError,match="Duplicate"):
        ic.export_surface(tmp_path/"bad.nc",stamps*2,layers*2)


def test_wrong_cache_is_rejected_even_if_sized_correctly(tmp_path,monkeypatch):
    label = "20180101"
    stem = f"CCTM_CGRID_{ic.RELEASE}_{label}.nc"
    (tmp_path/(stem+".bin")).write_bytes(bytes(ic.HEADER))
    (tmp_path/(stem+".o3")).write_bytes(bytes(ic.ROWS*ic.COLS*4))
    monkeypatch.setattr(ic,"inspect_header",lambda *args:({},57709252))
    with pytest.raises(ValueError,match="Unverified"):
        ic.check(tmp_path,label)
