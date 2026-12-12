"""Grid-gap repair into PCHIP retains only a genuine supported clock interval."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import VAR, ctx, hour, pipe

PCHIP="raster_task.pchip"


def graph(method):
    p={"grid_gap_recovery":True}
    if method == "linear":p["grid_gap_interior_only"]=True
    return dict(nodes=[dict(id="a",algorithm="reconstruction.grid_gap_"+method,parents=["source:0"],parameters=p),
                       dict(id="b",algorithm=PCHIP,parents=["a"],parameters={})],output="b")


def actual_source():
    d=hour(1)
    d[VAR].attrs["spatial_semantics"]="point_estimate"
    d[VAR].values[0,2,2]=np.nan
    return d


def selected_context(d):
    # Includes one exact recovered A centre and new off-grid coordinates.
    return replace(ctx(d),target_lat=(d.lat.values[1]+.07,d.lat.values[2],d.lat.values[4]+.03),
                          target_lon=(d.lon.values[1]+.09,d.lon.values[2],d.lon.values[4]+.02))


@pytest.mark.parametrize("method",["linear","cubic"])
def test_actual_one_hour_grid_gap_output_numerically_feeds_new_pchip_points(method):
    d=actual_source()
    c=selected_context(d)
    g=graph(method)
    p=pipe()
    a=p.run_graph(c,dict(nodes=g["nodes"][:1],output="a"),auto_bridge=False).data.dataset
    result=p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    out=result.data.dataset
    finite=np.isfinite(d[VAR].values)
    np.testing.assert_array_equal(a[VAR].values[finite],d[VAR].values[finite])
    expected=PchipInterpolator(a.lon,PchipInterpolator(a.lat,a[VAR].values[0],axis=0)(c.target_lat),axis=1)(c.target_lon)
    np.testing.assert_allclose(out[VAR],expected,rtol=0,atol=1e-10)
    assert out[VAR].values[1,1] == pytest.approx(a[VAR].values[0,2,2])
    q=d.copy(deep=True);q[VAR].values[0,1:4,1:4]+=.67
    z=p.run_graph(replace(c,sources=(EcoDataBundle(q),)),g,auto_bridge=False).data.dataset
    assert z[VAR].values[1,1]-out[VAR].values[1,1]>.4
    (_,raw),_=artifact(out,"pchip-known-supported-interval.nc",VAR)
    with xr.open_dataset(BytesIO(raw)) as read:
        np.testing.assert_array_equal(read[VAR],out[VAR])
        assert read.time.values==d.time.values[0]
        assert read.time.attrs["bounds"]=="time_bounds"
        np.testing.assert_array_equal(read.time_bounds,d.time_bounds.values[0])


@pytest.mark.parametrize("kind",["missing","shifted","reversed"])
def test_timed_grid_gap_pchip_will_not_claim_invalid_hour_bounds(kind):
    d=actual_source()
    if kind=="missing":
        d=d.drop_vars("time_bounds");d.time.attrs.pop("bounds")
    if kind=="shifted":
        d["time_bounds"]=d.time_bounds+np.timedelta64(1,"h")
    if kind=="reversed":
        d["time_bounds"]=(("time","edges"),d.time_bounds.values[:,::-1])
    with pytest.raises(DAGError,match="actual ordered UTC bounds"):
        pipe().run_graph(selected_context(d),graph("linear"),auto_bridge=False,allow_method_replanning=False)


def test_genuine_instant_not_invented_into_interval():
    d=actual_source().drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous")
    p=pipe().run_graph(selected_context(d),graph("cubic"),auto_bridge=False,allow_method_replanning=False)
    assert p.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert p.data.dataset.time.values==d.time.values[0]
    assert "time_bounds" not in p.data.dataset and "bounds" not in p.data.dataset.time.attrs
