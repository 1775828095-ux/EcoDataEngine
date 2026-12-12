"""Actual residual estimates, not raw measurement values, recover a surveyed hourly gap."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources

V, U, P = "pm25", "ug m-3", "mass_concentration_of_pm2p5_ambient_aerosol_in_air"
A, B, C = "fusion.residual", "baseline.temporal_nearest", "bridge.station_series"
D0 = np.datetime64("2025-09-15T02:00:00", "ns")
T = D0 + np.arange(7) * np.timedelta64(1, "h")
Y, X = 30.3 + np.arange(6)*.12, 110.1 + np.arange(6)*.14
CRS = "EPSG:4326"


def fixture(background_shift=0., gauge_shift=0., survey_value=340., held=34500., time_shift=0, raw_gap=True, hours=7):
    y,x=np.indices((6,6))
    clock = D0 + np.arange(hours) * np.timedelta64(1, "h")
    field=4.50+.21*y+.16*x+.015*y*x+.024*np.arange(hours)[:, None, None]
    field[2,5,5]+=background_shift
    if raw_gap:field[3::24,5,5]=np.nan
    attrs=dict(units=U,physical_variable=P,physical_definition="instantaneous PM2.5 mass concentration",
               data_kind="continuous",spatial_semantics="grid_estimate",temporal_semantics="instantaneous",
               source_role="model_estimate",time_basis="UTC")
    model=xr.Dataset({V:(("time","lat","lon"),field,attrs)},coords=dict(time=clock,lat=Y,lon=X),
        attrs=dict(crs=CRS,time_basis="UTC",source_id="separate-hourly-model",source_role="model_estimate"))
    model.time.attrs.update(time_basis="UTC",timezone="UTC")
    rows=[]
    for j,t in enumerate(clock):
        for i,(a,b) in enumerate(((1,1),(1,3),(2,1),(3,3))):
            label=np.datetime_as_string(t+np.timedelta64(time_shift,"m"),unit="s")+"Z"
            rows.append(dict(time=label,station_id=f"independent-station-{i}",latitude=Y[a],longitude=X[b],
                value=5.17+.024*j+.13*i+gauge_shift,variable=P,unit=U,split="train",qc_flag="VALID",source_role="measured"))
    rows.append(dict(rows[0],value=held,station_id="separate-locked-station",split="holdout"))
    gauges=xr.Dataset.from_dataframe(pd.DataFrame(rows).rename_axis("record")).assign_attrs(
        source_id="unrelated-measured-PM-network",source_role="measured",crs=CRS,time_basis="UTC",
        temporal_semantics="instantaneous",ecodata_resource_role="observations",
        ecodata_resource_for="separate-hourly-model",ecodata_resource_variable=V)
    survey=xr.Dataset({V:("time",[survey_value,survey_value],dict(attrs,spatial_semantics="point",source_role="measured"))},
        coords=dict(time=T[:2]-np.timedelta64(365,"D"),lat=Y[-1],lon=X[-1]),attrs=dict(
            crs=CRS,time_basis="UTC",source_role="measured",source_id="survey-geometry-only",
            entity_id="station-8",split="train",ecodata_resource_role="station_series_target",
            ecodata_resource_provenance="measured",
            ecodata_resource_for="separate-hourly-model",ecodata_resource_variable=V))
    return model,gauges,survey


def graph(background="source:0", obs="source:1", *, prefix=False):
    nodes=[dict(id="A",algorithm=A,parents=[background]+([obs] if obs is not None else []),parameters={})]
    if not prefix:nodes.append(dict(id="B",algorithm=B,parents=["A"],parameters={}))
    return dict(nodes=nodes,output=nodes[-1]["id"])


def context(model,gauges,survey):
    return AlgorithmContext((EcoDataBundle(model),EcoDataBundle(checked_observation_parent(gauges,field_metadata={}))),
        V,"continuous",parameters={"verified_station_target":station_target_from_dataset(survey,V)},
        model_constraints={"unit":U})


def check_product(product, before):
    sample=before[V].sel(lat=Y[-1],lon=X[-1]).values
    gaps=np.flatnonzero(np.isnan(sample))
    np.testing.assert_array_equal(gaps,np.arange(3,len(sample),24))
    expected=sample.copy()
    expected[gaps]=sample[gaps-1]
    np.testing.assert_array_equal(product[V],expected)
    np.testing.assert_array_equal(product.time,before.time)
    np.testing.assert_array_equal(product[V+"__recovered"],np.isnan(sample).astype(int))
    assert product[V].attrs["spatial_semantics"]=="point_estimate"
    assert product[V].attrs["source_role"]=="model_estimate"
    assert product[V].attrs["units"]==U
    assert product.attrs["entity_id"]=="station-8"


def test_registered_residual_scoped_ape_bridge_requires_actual_a_receipt():
    c=context(*fixture())
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    before=pipe.run_graph(c,graph(prefix=True),auto_bridge=False).data.dataset
    p=pipe.run_graph(c,graph(),allow_method_replanning=False)
    assert p.report["connection"]["planner"]=="APE"
    assert [n["algorithm"] for n in p.report["graph"]["nodes"]]==[A,C,B]
    check_product(p.data.dataset,before)
    for edited in (
            replace(c,parameters={}),
            context(*fixture(time_shift=13)),
            context(*fixture(raw_gap=False))):
        with pytest.raises(ValueError):
            pipe.run_graph(edited,graph(),allow_method_replanning=False)
    forged=replace(c,sources=(EcoDataBundle(before),))
    raw_as_A=graph()["nodes"][-1]
    raw_as_A["parents"]=["source:0"]
    with pytest.raises(ValueError,match="Continuous per-entity time series required"):
        pipe.run_graph(forged,dict(nodes=[raw_as_A],output="B"),allow_method_replanning=False)


def scanned(directory, **params):
    directory.mkdir()
    model,measurements,survey=fixture(hours=24*12,**params)
    raw_context=context(model,measurements,survey)
    before=UnifiedAlgorithmPipeline(platform_registry()).run_graph(raw_context,graph(prefix=True),auto_bridge=False).data.dataset
    model.to_netcdf(directory/"background.nc")
    measurements.to_netcdf(directory/"independent-gauges.nc")
    survey.to_netcdf(directory/"station-survey.nc")
    scan,_=Scanner().scan(directory)
    fields,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        name="value" if row["name"]=="independent-gauges.nc" else V
        j,item=next((j,item) for j,item in enumerate(row["fields"],1) if item["name"]==name)
        fields[row["name"]]=fid=f"D{i}.F{j}"
        approved[fid]={"variable_name":item["name"],"header":item.get("original_header",item["name"])}
    a,b=fields["background.nc"],fields["independent-gauges.nc"]
    protocol=make_field_workflow_protocol(scan,{"fields":[a,b]}, {}, approved)
    include_training_resources(scan,protocol,approved)
    row=field_workflow_option(dict(graph=graph(a,None)),
        dict(id="actual-hourly-residual",field_workflow_protocol=protocol))
    assert row["automatic_connections"] == [dict(node="A",role="measured_station_parent",field=b)]
    assert "station_series_target" not in row.get("resource_bindings",{})
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    trial=next(t for t in row["field_trials"] if t["status"]=="PASS" and t["phase"]=="development")
    assert [n["algorithm"] for n in trial["public_executed_graph"]["nodes"]]==[A,C,B]
    product,_,report=field_workflows.execute(scan,row,full=True,frozen_graph=trial["public_executed_graph"])
    assert trial["public_executed_graph"]==report["public_executed_graph"]
    with xr.open_dataset(BytesIO(product[1])) as ds:
        check_product(ds,before)
        return ds.load()


def test_real_scanner_binds_station_geometry_and_separate_retained_conditioning(tmp_path):
    b=scanned(tmp_path/"a")
    changed=scanned(tmp_path/"source-delta",background_shift=.71)
    d=(changed[V]-b[V]).values
    assert np.flatnonzero(np.abs(d)>1e-10).tolist()==[2,3]
    np.testing.assert_allclose(d[[2,3]],.71,atol=1e-10)
    gauges=scanned(tmp_path/"independent-gauge-delta",gauge_shift=.23)
    np.testing.assert_allclose(gauges[V]-b[V],.23,rtol=0,atol=1e-10)
    inert=scanned(tmp_path/"irrelevant-held-and-geometry-metadata",held=-4644.,survey_value=78964.)
    np.testing.assert_array_equal(inert[V],b[V])



def test_residual_to_hourly_linear_uses_two_real_parent_anchors_without_endpoint_extrapolation():
    model,gauge,survey=fixture()
    c=context(model,gauge,survey)
    p=UnifiedAlgorithmPipeline(platform_registry())
    a=p.run_graph(c,graph(prefix=True),auto_bridge=False).data.dataset[V].isel(lat=-1,lon=-1)
    g=graph()
    g["nodes"][-1]["algorithm"]="baseline.temporal_linear"
    result=p.run_graph(c,g,allow_method_replanning=False)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[A,C,"baseline.temporal_linear"]
    out=result.data.dataset
    assert np.isnan(a[3]) and out[V+"__recovered"].isel(time=3).item()==1
    assert out[V].isel(time=3).item()==pytest.approx((a[2]+a[4]).item()*.5)
    assert out[V].attrs["source_role"]=="model_estimate"
    edge=model.copy(deep=True)
    edge[V].values[0,-1,-1]=np.nan
    with pytest.raises(ValueError,match="Continuous per-entity"):
        p.run_graph(context(edge,gauge,survey),g,allow_method_replanning=False)
    with pytest.raises(ValueError):
        p.run_graph(replace(c,parameters={}),g,allow_method_replanning=False)
