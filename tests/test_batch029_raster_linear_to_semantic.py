"""A real source brackets both steps; no fabricated timestamps as observations."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import hour, ctx, VAR


def scene(kind="valid"):
    raw = hour(9).isel(time=[0, 2, 4, 6, 8])
    if kind != "interval":
        raw = raw.drop_vars("time_bounds")
        raw.time.attrs.pop("bounds")
        raw[VAR].attrs.update(temporal_semantics="instantaneous")
    if kind == "wrong-clock":
        raw.attrs["time_basis"] = "Europe/Paris"
    if kind == "unknown-clock":
        raw.attrs.pop("time_basis")
        raw.time.attrs.pop("timezone",None)
    if kind == "missing":
        raw[VAR].values[1, 3, 4] = np.nan
    raw[VAR].values += ((np.arange(5) ** 2)/6)[:, None, None]
    t = raw.time.values[0]
    targets = t+np.arange(1,8,2).astype("timedelta64[h]")
    if kind == "outside":
        targets[0] = t-np.timedelta64(1,"h")
    case = replace(ctx(raw), parameters={"raster_target_times": [str(x) for x in targets]})
    return case,raw,t+np.arange(2,15).astype("timedelta64[30m]")


def graph(which="temporal.semantic"):
    return dict(nodes=[dict(id="bracket",algorithm="temporal.raster_linear",parents=["source:0"],parameters={}),
                       dict(id="fine",algorithm=which,parents=["bracket"],
                            parameters={"target_time_frequency":"30min"})],output="fine")


def run(c, which="temporal.semantic"):
    r=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,graph(which),
        auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return r


@pytest.mark.parametrize("which",["temporal.semantic","temporal.semantic_resample"])
def test_actual_two_timing_steps_use_raw_donor_and_keep_clock(which):
    c,raw,wanted=scene()
    a=run(c,which)
    b=a.data.dataset; mid=raw[VAR].values
    nested=np.array([np.interp(np.arange(2,15)/2,[1,3,5,7],q)
                     for q in (.5*(mid[:-1]+mid[1:])).reshape(4,-1).T]).T.reshape(13,6,6)
    np.testing.assert_allclose(b[VAR],nested,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(b.time,wanted)
    assert b.time.attrs["timezone"]=="UTC" and "time_bounds" not in b
    assert b[VAR].attrs["temporal_semantics"]=="instantaneous"
    measured=raw.copy(deep=True);measured[VAR].values[2,3,4]+=2
    actual=run(replace(c,sources=(EcoDataBundle(measured),)),which).data.dataset[VAR].values
    expected=np.zeros_like(nested);expected[:,3,4]=np.interp(np.arange(2,15)/2,[1,3,5,7],[0,1,1,0])
    np.testing.assert_allclose(actual-b[VAR].values,expected,atol=1e-9,rtol=0)
    data,_,_=export_dataset_as(b,"actual_raster_temporal_brackets","NetCDF",VAR)
    with xr.open_dataset(BytesIO(data)) as readback:
        xr.testing.assert_equal(readback[VAR],b[VAR])
        assert readback.time.attrs["timezone"]=="UTC" and "time_bounds" not in readback
    rec=next(t for t in a.report["trace"] if t["operation"]=="temporal.raster_linear")
    assert rec["outputs"]["field"]["metadata"]["report"]["extrapolation"]=="forbidden; verified UTC brackets"


@pytest.mark.parametrize("kind,reason",[
    ("outside","finite actual native UTC anchors"),
    ("missing","finite actual native UTC anchors"),
    ("interval","true instantaneous UTC values"),
    ("wrong-clock","true instantaneous UTC values"),
    ("unknown-clock","true instantaneous UTC values"),
])
def test_refuses_fabricated_source_points(kind,reason):
    c,_,_=scene(kind)
    with pytest.raises(DAGError,match=reason):
        run(c)
