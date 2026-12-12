"""A valid model point chain does not turn current values into measured history."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch049_measured_calendar_month_recovery import inputs, V

A="bridge.points_to_grid"
C="bridge.station_series"
B="reconstruction.daily_month_mean"
a=("A",A,["source:0","source:1"],{"method":"linear"})
c0=("C",C,["A"],{"series_kind":"daily_precipitation"})
b=("B",B,["C"],{})
I=8


def fixture(delta=0.):
    app,ref,c=inputs(0.)
    # Independent physically defined controlled model rain, not
    # stations nor cell-integrated values. All 4 native source estimates
    # absent on one specific true UTC day, otherwise each is finite.
    y=float(app.lat.item());x=float(app.lon.item())
    pts=xr.Dataset({V:(("time","point"),.53+.036*np.arange(len(app.time))[:,None]+.04*np.arange(4)[None,:],
                         dict(app[V].attrs,spatial_semantics="point_estimate",source_role="model_estimate")),
                    "time_bounds":app.time_bounds},
        coords=dict(time=app.time,point=np.arange(4),lat=("point",[y-.12,y-.12,y+.12,y+.12]),
                    lon=("point",[x-.1,x+.1,x-.1,x+.1])),
        attrs=dict(source_id="original-independent-native-modeled-point-network",time_basis="UTC",
                   crs="EPSG:4326",source_role="model_estimate"))
    pts[V].values[I]=np.nan
    pts[V].values[I-1]+=delta
    g=xr.Dataset(coords=dict(lat=[y-.062,y+.063],lon=[x-.049,x+.048]),
                 attrs=dict(crs="EPSG:4326",source_id="independent-target-geometry-only"))
    ref=ref.assign_attrs(ecodata_resource_for=pts.attrs["source_id"])
    params={k:v for k,v in c.parameters.items() if k!="fitted_state"}
    params["prior_resources"]={"training_reference":ref}
    return replace(c,sources=(EcoDataBundle(pts),EcoDataBundle(g)),parameters=params,
                   model_constraints={"output_unit":"mm/day"}),pts,g,ref


def test_actual_points_to_grid_station_and_calendar_protects_modeled_provenance_and_prior():
    ctx,p,_,ref=fixture();independent_shift,*_=fixture(.53)
    actual=run(ctx,graph(a,c0,b));out=actual.data.dataset
    got=backend_report(actual,B)
    assert got["verified_modeled_precipitation_site_not_measured"] is True
    assert got["verified_calendar_recovery_prior"]["used_current_or_scored_labels"] is False
    assert got["verified_calendar_recovery_prior"]["verified_native_measured_days"]==len(ref.time)
    assert out[V].attrs["source_role"]=="model_estimate"
    assert out[V].attrs["spatial_semantics"]=="point_estimate"
    assert out[V+"__recovered"].sum().item()==1
    np.testing.assert_array_equal(out.time_bounds,p.time_bounds)
    only_A=run(independent_shift,graph(a,c0,b)).data.dataset
    assert only_A[V].isel(time=I).item()==out[V].isel(time=I).item()
    assert (only_A[V]-out[V]).isel(time=I-1).item()==pytest.approx(.53)
    netcdf(out,V)


@pytest.mark.parametrize("fault",["measured-input","held-target","stale-archive","wrong-clock","held-history","wrong-site",
                                  "reuse-original-source","acceptance","bad-state","model-instead-of-prior"])
def test_cannot_manufacture_native_history_or_replace_locked_input(fault):
    case,p,g,ref=fixture()
    if fault=="measured-input":p=p.assign_attrs(source_role="measured")
    if fault=="held-target":g=g.assign_attrs(split="holdout")
    if fault=="wrong-clock":
        p=p.copy(deep=True);p.time_bounds.values[:]+=np.timedelta64(1,"h")
    if fault=="held-history":ref=ref.assign_attrs(split="holdout")
    if fault=="wrong-site":ref=ref.assign_attrs(station_id="another-site",entity_id="another-site")
    if fault=="reuse-original-source":ref=ref.assign_attrs(source_id=p.attrs["source_id"])
    if fault=="model-instead-of-prior":ref=ref.assign_attrs(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    params={**case.parameters,"prior_resources":{"training_reference":ref}}
    if fault=="bad-state":params["fitted_state"]=inputs(0.)[2].parameters["fitted_state"]
    case=replace(case,sources=(EcoDataBundle(p),EcoDataBundle(g)),parameters=params)
    if fault=="acceptance":
        with pytest.raises(ValueError,match="independent earlier measured"):
            execute_field_graph(graph(a,c0,b),platform_registry(),case,auto_bridge=False,phase="acceptance")
    elif fault=="stale-archive":
        scope=replace(case,model_constraints={"output_unit":"mm/day"})
        detached=run(scope,graph(a,c0)).data.dataset
        with pytest.raises(ValueError,match="point daily|fitted state|fitted_state"):
            run(replace(scope,sources=(EcoDataBundle(detached),)),graph((b[0],B,["source:0"],{})))
    else:
        with pytest.raises(ValueError):
            run(case,graph(a,c0,b))
