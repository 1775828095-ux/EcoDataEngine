"""Legacy spatial raster adapter must not move, invent, or silently fill a daily interval."""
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

V = "precip"
A = "raster_task.spatial.nearest"
TAKE = "bridge.station_series"
B = "reconstruction.daily_linear"


def node(identifier, method, parent, **parameters):
    return dict(id=identifier, algorithm=method, parents=[parent], parameters=parameters)


def fixture(clock, periods=5):
    date = pd.date_range(f"2025-02-10T{clock}", periods=periods, freq="D")
    v = 1.+np.arange(periods)[:,None,None]+np.arange(3)[None,:,None]+np.arange(3)[None,None,:]*.1
    v[2] = np.nan
    y, x = [34.125,34.375,34.625],[-120.125,-119.875,-119.625]
    d = xr.Dataset({V:(("time","lat","lon"),v,dict(units="mm",physical_variable="precipitation_amount",
                  temporal_semantics="accumulation",spatial_semantics="cell_mean",time_basis="UTC")),
        "time_bounds":(("time","bounds"),np.column_stack([date.values-np.timedelta64(1,"D"),date.values]))},
        coords=dict(time=date,lat=y,lon=x),attrs=dict(source_id="independent-original-model-daily",
                  source_role="model_estimate",crs="EPSG:4326",time_basis="UTC"))
    d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    d.time.encoding["units"] = d.time_bounds.encoding["units"] = "hours since 2025-01-01"
    survey = xr.Dataset(coords=dict(lat=34.41,lon=-119.88),attrs=dict(source_id="physical-gauge-survey-coords-only",
                         source_role="measured",station_id="surveyed-site",crs="EPSG:4326"))
    config = AlgorithmContext((EcoDataBundle(d),),V,"continuous",(34.30,34.51,34.6),(-120.0,-119.79,-119.70),
                              parameters=dict(verified_station_target=station_target_from_dataset(survey)))
    return d,config


def run(context,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


@pytest.mark.parametrize("clock",["00:00","12:00"])
def test_actual_daily_raster_donors_and_bounds_survive_and_only_B_fills(clock):
    raw,c=fixture(clock)
    a,site,b=node("a",A,"source:0"),node("site",TAKE,"a",series_kind="daily_precipitation"),node("b",B,"site")
    d=run(c,a)
    assert d[V].dims==("time","lat","lon")
    assert d[V].attrs["source_role"]=="model_estimate" and d[V].attrs["spatial_semantics"]=="grid_estimate"
    assert d[V].isel(time=2).isnull().all().item()
    np.testing.assert_array_equal(d.time,raw.time)
    np.testing.assert_array_equal(d.time_bounds,raw.time_bounds)
    f=run(c,a,site,b)
    assert f[V].attrs["units"]=="mm/day" and f[V].attrs["source_role"]=="model_estimate"
    assert f[V+"__recovered"].sum().item()==1 and np.isfinite(f[V]).all().item()
    # Different target raster spacing means A chooses y=34.625, not the
    # native y=34.375 that direct sampling of the old raster would choose.
    assert f[V].isel(time=2).item()==pytest.approx(5.1)
    draft=raw.copy(deep=True)
    draft[V].values[3,2,1]+=.75
    q=replace(c,sources=(EcoDataBundle(draft),))
    assert run(q,a,site,b)[V].isel(time=2).item()-f[V].isel(time=2).item()==pytest.approx(.375)
    direct=dict(site,parents=["source:0"])
    np.testing.assert_allclose(run(q,direct,b)[V],run(c,direct,b)[V])
    with xr.open_dataset(BytesIO(f.to_netcdf())) as out:
        np.testing.assert_allclose(out[V],f[V])
        np.testing.assert_array_equal(out.time_bounds,raw.time_bounds)


@pytest.mark.parametrize("error,why",[("partial","not partial"),("opening","missing opening"),("clock","Time bounds"),
   ("repeat","same raster geometry"),("outside","in-domain"),("same_source","independent surveyed"),("protected","Protected evaluation"),
   ("stale","original model amounts"),("no_station","Explicit single labelled raster")])
def test_nearest_multiday_rejects_invalid_support_without_enabling_unscoped_raster(error,why):
    raw,c=fixture("12:00")
    if error=="partial":raw[V].values[1,1,1]=np.nan
    elif error=="opening":raw[V].values[0]=np.nan
    elif error=="clock":raw["time_bounds"].values[1,1]-=np.timedelta64(1,"h")
    elif error=="repeat":c=replace(c,target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values))
    elif error=="outside":c=replace(c,target_lon=(-120.3,-119.8,-119.7))
    elif error=="same_source":raw.attrs["source_id"]="physical-gauge-survey-coords-only"
    elif error=="protected":raw.attrs["split"]="holdout"
    elif error=="stale":raw.attrs["bias_adjustment_applied"]="bias.prior_series_ratio"
    else:c=replace(c,parameters={})
    with pytest.raises(DAGError,match=why):
        run(c,node("a",A,"source:0"))


def test_desktop_inserts_site_bridge_and_reads_frozen_netcdf(tmp_path):
    from ecodata.desktop.field_workflows import execute,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    raw,c=fixture("00:00", periods=14)
    place=c.parameters["verified_station_target"]
    survey=xr.Dataset({V:(("lat","lon"),[[np.nan]],dict(units="mm",spatial_semantics="point",source_role="measured"))},
        coords=dict(lat=[place["lat"]],lon=[place["lon"]]),attrs=dict(source_id=place["source_id"],source_role="measured",
        station_id=place["entity_id"],crs="EPSG:4326",ecodata_resource_role="station_series_target",
        ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=V,ecodata_resource_provenance="measured"))
    geom=xr.Dataset({"domain":(("lat","lon"),np.zeros((3,3)))},
        coords=dict(lat=list(c.target_lat),lon=list(c.target_lon)),attrs=dict(crs="EPSG:4326"))
    for name,ds in [("active",raw),("survey",survey),("approved-geometry",geom)]:
        ds.to_netcdf(tmp_path/f"{name}.nc")
    scan,_=Scanner().scan(tmp_path)
    approved,selected={},{}
    for ix,item in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(item["fields"],1) if f["name"] in {V,"domain"})
        selected[item["name"]]=key=f"D{ix}.F{j}"
        approved[key]=dict(variable_name=f["name"],header=f.get("original_header",f["name"]))
    source,grid=selected["active.nc"],selected["approved-geometry.nc"]
    proto=make_field_workflow_protocol(scan,dict(fields=[source,grid]),{},approved)
    include_training_resources(scan,proto,approved)
    graph=dict(nodes=[node("a",A,source),node("b",B,"a")],output="b")
    row=field_workflow_option(dict(graph=graph,resource_bindings=dict(target_grid=grid)),
        dict(id="test-b32-bounded-raster-to-daily-rain",field_workflow_protocol=proto))
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    trial=next(t for t in row["field_trials"] if t["phase"]=="development" and t["status"]=="PASS")
    assert [n["algorithm"] for n in trial["public_executed_graph"]["nodes"]]==[A,TAKE,B]
    file,_,receipt=execute(scan,row,full=True,frozen_graph=trial["public_executed_graph"])
    assert receipt["public_executed_graph"]==trial["public_executed_graph"]
    with xr.open_dataset(BytesIO(file[1])) as output:
        assert output[V].isel(time=2).item()==pytest.approx(5.1)
        assert output[V+"__recovered"].sum().item()==1
        np.testing.assert_array_equal(output.time_bounds,raw.time_bounds)
