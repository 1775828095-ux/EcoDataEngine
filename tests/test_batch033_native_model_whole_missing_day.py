"""Never borrow a different day's original area or call an estimate a measurement."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle

V="precipitation"
B="reconstruction.daily_nearest"
FF="reconstruction.daily_ffill"
NEAR="temporal.raster_nearest"
RULE="bridge.station_series"
GAP=3


def node(identifier,method,parent,**parameters):
    return dict(id=identifier,algorithm=method,parents=[parent],parameters=parameters)


def fixture(kind):
    date=pd.date_range("2025-02-12T12:00",periods=7,freq="D")
    a=3+np.arange(7)[:,None,None]*.22+np.arange(5)[None,:,None]*.13+np.arange(5)[None,None,:]*.14
    a[GAP]=np.nan
    if kind!=NEAR:
        a[GAP-1,2,2]=np.nan
    raw=xr.Dataset({V:(("time","lat","lon"),a,dict(units="mm",physical_variable="precipitation_amount",
                   spatial_semantics="cell_mean",temporal_semantics="accumulation",time_basis="UTC")),
        "time_bounds":(("time","bounds"),np.column_stack([(date-pd.Timedelta(days=1)).values,date.values]))},
        coords=dict(time=date,lat=35.+np.arange(5)*.2,lon=-119.4+np.arange(5)*.2),
        attrs=dict(source_id="controlled-original-rain-raster",source_role="model_estimate",crs="EPSG:4326",time_basis="UTC"))
    raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2025-01-01"
    approved=xr.Dataset(coords=dict(lat=35.41,lon=-119.01),attrs=dict(crs="EPSG:4326",source_role="measured",
        source_id="separate-station-survey-geometry",station_id="surveyed-site"))
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",parameters=dict(verified_station_target=station_target_from_dataset(approved),
           raster_target_times=list(map(str,date[1:-1]))))
    return c,raw


def execute(c,*nodes):
    p=UnifiedAlgorithmPipeline(platform_registry())
    graph=dict(nodes=list(nodes),output=nodes[-1]["id"])
    return p.run_graph(c,graph,auto_bridge=False,allow_method_replanning=False).data.dataset


@pytest.mark.parametrize("A",["reconstruction.grid_gap_linear","reconstruction.grid_gap_cubic",NEAR])
def test_two_stage_daily_scope_requires_actual_original_histories_and_keeps_time(A):
    c,raw=fixture(A)
    n=A!=NEAR
    a=node("A",A,"source:0",**({"grid_gap_recovery":True} if n else {}))
    take=node("site",RULE,"A",series_kind="daily_precipitation")
    b=node("B",B if n else FF,"site")
    out=execute(c,a)
    f=execute(c,a,take,b)
    day=raw.time.values[GAP]
    np.testing.assert_array_equal(f.time_bounds.values,raw.time_bounds.values if n else raw.time_bounds.values[1:-1])
    assert np.isfinite(f[V]).all().item() and out[V].sel(time=day).isnull().all().item()
    assert f[V].attrs["source_role"]=="model_estimate" and f[V].attrs["spatial_semantics"]=="point_estimate"
    c2=replace(c,model_constraints={"output_unit":"mm/day"})
    known=execute(c2,a,take)
    donor=known[V].sel(time=raw.time.values[GAP-1]).item()
    assert known[V].sel(time=day).isnull().item()
    assert f[V].sel(time=day).item()==pytest.approx(donor)
    edited=raw.copy(deep=True)
    if n:
        assert out.grid_gap_recovered.sum().item()==1 and f.grid_gap_recovered.sum().item()==2
        edited[V].values[GAP-1]+=.5
    else:
        edited[V].values[GAP-1,2,2]+=.5
    revised=replace(c,sources=(EcoDataBundle(edited),))
    assert execute(revised,a,take,b)[V].sel(time=day).item()-donor==pytest.approx(.5)
    if n:
        raw_site=dict(take,parents=["source:0"])
        np.testing.assert_allclose(execute(c,raw_site,b)[V].sel(time=day),execute(revised,raw_site,b)[V].sel(time=day))
    else:
        removed=raw.copy(deep=True);removed[V].values[0,2,2]+=3.
        revised=replace(c,sources=(EcoDataBundle(removed),))
        np.testing.assert_array_equal(execute(revised,a,take,b)[V],f[V])
    with xr.open_dataset(BytesIO(f.to_netcdf())) as read:
        np.testing.assert_allclose(read[V],f[V])
        np.testing.assert_array_equal(read.time_bounds,f.time_bounds)


@pytest.mark.parametrize(("A","fault","diagnosis"),[
    ("reconstruction.grid_gap_cubic","adjacent","sparse isolated"),
    ("reconstruction.grid_gap_linear","adjacent","sparse isolated"),
    ("reconstruction.grid_gap_cubic","clock","Time bounds"),
    ("reconstruction.grid_gap_linear","edge","one actual bounded interior"),
    ("reconstruction.grid_gap_linear","protected","Protected evaluation"),
    ("reconstruction.grid_gap_linear","no-site","At least four real visible"),
    (NEAR,"adjacent","partially missing"),
    (NEAR,"clock","interval bounds"),
    (NEAR,"moving-date","cannot move an interval"),
    (NEAR,"stale","original WGS84 model rainfall"),
])
def test_invalid_role_spatial_coverage_or_clock_not_admitted(A,fault,diagnosis):
    c,d=fixture(A)
    a=node("A",A,"source:0",**({"grid_gap_recovery":True} if A!=NEAR else {}))
    if fault=="adjacent":d[V].values[GAP-1,2,1]=np.nan
    elif fault=="edge":d[V].values[0]=np.nan
    elif fault=="clock":
        d["time_bounds"].values[GAP,1]-=np.timedelta64(1,"h")
    elif fault=="protected":d.attrs["split"]="holdout"
    elif fault=="no-site":c=replace(c,parameters={})
    elif fault=="moving-date":
        times=pd.DatetimeIndex(d.time.values[1:-1])+pd.Timedelta(hours=1)
        c=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,times))))
    else:d.attrs["bias_adjustment_applied"]="previous adjustment"
    with pytest.raises(DAGError,match=diagnosis):
        execute(c,a)
