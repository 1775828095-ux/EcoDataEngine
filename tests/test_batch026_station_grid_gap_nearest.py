"""Actual nearest implementation, NetCDF-backed replay, exact preselected UTC station."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import execute, selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

A = "reconstruction.grid_gap_nearest"
B = "fusion.station_grid_ratio"
V = "precip"
SITE = "verified-engineering-station-26"
APP = pd.date_range("2024-01-25", periods=72, freq="D")
OLD = pd.date_range("2020-01-01", periods=366, freq="D")
LAT = [30.21, 30.38, 30.49, 30.51, 30.67, 30.77, 30.87]
LON = [110.20, 110.31, 110.42, 110.53, 110.64, 110.75, 110.86]
MODEL = "verified-grid-26"
GAUGE = "unique-original-gauge-26"
FACTOR = 1.73
REGISTRY = platform_registry()


def daily(t, values, *, site=False, role=None):
    edges = np.column_stack([t, t+pd.Timedelta(days=1)])
    d = xr.Dataset({V:(("time","lat","lon"), values, dict(
        units="mm/day", data_kind="continuous", physical_variable="precipitation_amount",
        physical_definition="Water-equivalent accumulated depth over exactly one UTC day",
        temporal_semantics="accumulation", spatial_semantics="point" if site else "grid_estimate")),
        "time_bounds":(("time","edge"),edges)},
        coords=dict(time=edges[:,1],lat=[LAT[3]] if site else LAT,lon=[LON[3]] if site else LON),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=GAUGE if site else MODEL,
            source_role="measured" if site else "simulation",**(dict(station_id=SITE) if site else {})))
    d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 1990-01-01"
    if role:
        d.attrs.update(ecodata_resource_role=role,ecodata_resource_for=GAUGE if role=="training_reference" else MODEL,
                       ecodata_resource_variable=V)
    if role in {"historical_simulation","training_reference"}:
        d.attrs.update(split="train",training_end=str(t[-1]))
    return d


def file_fixture(place, *, move=0., prior_only_change=0., fault=None):
    place.mkdir()
    y,x=np.mgrid[:7,:7]
    def grids(n):
        return 4.+np.arange(n)[:,None,None]%17+.3*y[None]+.61*x[None]+.15*x[None]*y[None]
    current=grids(len(APP))
    prior=grids(len(OLD))
    current[8,2,3]+=move
    forecast=current[:,3,3].copy()
    historical=prior[:,3,3].copy()
    earlier_days=[19,157,225]
    forecast[8]=current[8,2,3]
    historical[earlier_days]=prior[earlier_days,2,3]
    current[8,3,3]=np.nan
    prior[earlier_days,3,3]=np.nan
    observed=13.+np.arange(len(APP))%20
    observed[[8,31]]=np.nan
    files={"a-grid.nc":daily(APP,current),"b-station.nc":daily(APP,observed[:,None,None],site=True,role="observations"),
           "c-raw-earlier-grid.nc":daily(OLD,prior,role="historical_simulation"),
           "d-earlier-station.nc":daily(OLD,(historical*(FACTOR+prior_only_change))[:,None,None],site=True,role="training_reference")}
    if fault=="held":
        files["d-earlier-station.nc"].attrs["split"]="final_test"
    if fault=="areal":
        for fn in ("a-grid.nc","c-raw-earlier-grid.nc"):
            files[fn][V].attrs["spatial_semantics"]="cell_mean"
    if fault=="edge":
        files["a-grid.nc"][V].values[12,0,0]=np.nan
    if fault=="cluster":
        files["a-grid.nc"][V].values[8,3,4]=np.nan
    if fault=="source_site_not_affected":
        f=files["a-grid.nc"][V].values
        f[8,3,3]=forecast[8];f[8,3,4]=np.nan
    if fault=="earlier_site_not_affected":
        f=files["c-raw-earlier-grid.nc"][V].values
        f[earlier_days,3,3]=historical[earlier_days];f[earlier_days,3,4]=np.nan
    if fault=="clock":
        files["a-grid.nc"].time_bounds.values[3,0]+=np.timedelta64(1,"h")
    if fault=="geo":
        files["c-raw-earlier-grid.nc"]=files["c-raw-earlier-grid.nc"].assign_coords(lat=np.array(LAT)+.01)
    for n,d in files.items():
        d.to_netcdf(place/n)
    scan,_=Scanner().scan(place)
    ids={item["name"]:next(f"D{i}.F{j}" for j,v in enumerate(item["fields"],1) if v["name"]==V)
        for i,item in enumerate(scan["rows"],1)}
    graph=dict(nodes=[dict(id="gap",algorithm=A,parents=[ids["a-grid.nc"]],parameters=dict(grid_gap_recovery=True)),
                     dict(id="ratio",algorithm=B,parents=["gap"],parameters={})],output="ratio")
    opt=field_workflow_option(dict(graph=graph,variable=V),dict(id="daily-nearest-and-station-ratio",
                 field_workflow_protocol=make_field_workflow_protocol(scan,dict(fields=list(ids.values())),{},{})))
    return scan,opt,files["b-station.nc"],forecast


def selected(path, **kw):
    scan,row,station,model=file_fixture(path,**kw)
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    final=selected_result(scan,row)
    report=final["original_report"][0]
    assert [i["algorithm"] for i in report["executed_graph"]["nodes"]]==[A,B]
    assert report["output_read_back"] and "formal_acceptance" not in report
    train=next(x["outputs"]["field"]["metadata"]["report"] for x in report["trace"] if x["operation"]==B)
    assert train["training_pairs"]==366 and not train["reference_used"]
    gap=train["historical_replay"]["checked_nearest_grid_gap"]
    assert gap["application"]["site_days"]==1 and gap["earlier"]["site_days"]==3
    assert gap["no_app_data_used_in_history"]
    with xr.open_dataset(BytesIO(final["files"][0][1])) as got:
        values=got[V].values[:,0,0]
        target=station[V].values[:,0,0]
        valid=np.isfinite(target)
        np.testing.assert_array_equal(values[valid],target[valid])
        np.testing.assert_allclose(values[~valid],model[~valid]*(FACTOR+kw.get("prior_only_change",0.)),rtol=0,atol=1e-10)
        np.testing.assert_array_equal(got.time_bounds,station.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(got[V+"__recovered"].values),[8,31])
    return values


def test_actual_netCDF_daily_station_chain_replays_prior_without_using_application_measurements(tmp_path):
    base=selected(tmp_path/"base")
    shift=selected(tmp_path/"A_donor_change",move=4.)
    gauge=selected(tmp_path/"separate-prior-measurement-change",prior_only_change=.15)
    d=shift-base
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[8]
    assert d[8]==pytest.approx(6.92)
    assert np.flatnonzero(abs(gauge-base)>1e-10).tolist()==[8,31]


def test_nearest_writes_to_a_real_copy_even_on_lazy_netcdf(tmp_path):
    folder=tmp_path/"fixture"
    file_fixture(folder)
    with xr.open_dataset(folder/"a-grid.nc",cache=False) as source:
        expected=source[V].values.copy()
        assert np.isnan(expected[8,3,3])
        expected[8,3,3]=expected[8,2,3]
        ctx=AlgorithmContext((EcoDataBundle(source),),V,"continuous")
        result=UnifiedAlgorithmPipeline(REGISTRY).run_graph(ctx,dict(nodes=[dict(id="a",algorithm=A,
             parents=["source:0"],parameters=dict(grid_gap_recovery=True))],output="a"),
             auto_bridge=False,allow_method_replanning=False).data.dataset
        np.testing.assert_array_equal(result[V].values,expected)
        assert np.isnan(source[V].values[8,3,3])
        np.testing.assert_array_equal(result.time_bounds,source.time_bounds)


@pytest.mark.parametrize(("fault","word"),[
    ("held","Missing checked earlier"),("areal","modeled centre"),("edge","isolated interior"),
    ("cluster","isolated interior"),("geo","disagree"),("clock","accumulation intervals"),
    ("source_site_not_affected","true missing station day"),
    ("earlier_site_not_affected","same station centre"),
])
def test_nearest_grid_gap_station_replay_never_uses_protected_false_or_unsupported_inputs(tmp_path,fault,word):
    scan,row,_,_=file_fixture(tmp_path/"bad",fault=fault)
    with pytest.raises(ValueError,match=word):
        execute(scan,row,full=True,frozen_graph=row["graph"])
