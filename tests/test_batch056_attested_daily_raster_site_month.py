"""Genuine bounded remapping plus independent site history, with no measured-role invention."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch049_measured_calendar_month_recovery import inputs, V

REMAPPERS=["spatial.nearest","raster_task.fusion.idw","raster_task.spatial.bilinear","raster_task.station.metpy_linear"]
B="reconstruction.daily_month_mean"
SITE=("site","bridge.station_series",["A"],dict(series_kind="daily_precipitation"))
TAIL=("tail",B,["site"],{})
GAP=8

def fixture():
    m,ref,c=inputs(0.)
    y=float(m.lat.item());x=float(m.lon.item())
    spatial=np.array([[.5,.32],[.92,1.21]])
    vals=.04*np.arange(len(m.time))[:,None,None]+spatial[None]
    attrs=dict(m[V].attrs,data_kind="continuous",units="mm",
               source_role="model_estimate",spatial_semantics="grid_estimate")
    d=xr.Dataset({V:(("time","lat","lon"),vals,attrs),"time_bounds":m.time_bounds},
      coords=dict(lat=[y-.25,y+.22],lon=[x-.24,x+.23],time=m.time),
      attrs=dict(source_id="original-control-two-by-two-native-model-B56",source_role="model_estimate",
                 crs="EPSG:4326",time_basis="UTC"))
    d[V].values[GAP]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),),model_constraints={"output_unit":"mm/day"},
      target_lat=(y-.15,y+.037,y+.11),target_lon=(x-.14,x+.022,x+.12),
      parameters={k:v for k,v in c.parameters.items() if k not in ("prior_resources","fitted_state")})
    return c,d,ref

def spec(method):
    return ("A",method,["source:0"],{})

def refs(c,r,stage):
    p=run(c,graph(stage,SITE)).data.dataset
    r=r.copy(deep=True).assign_attrs(ecodata_resource_for=c.sources[0].dataset.attrs["source_id"])
    r[V].attrs["physical_definition"]=p[V].attrs["physical_definition"]
    return replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":r}})

@pytest.mark.parametrize("method",REMAPPERS)
def test_actually_bound_model_remapping_reaches_independent_measurement_history_without_relabel(method):
    c,d,r=fixture()
    a=spec(method);c=refs(c,r,a)
    full=run(c,graph(a,SITE,TAIL));p=full.data.dataset
    proof=backend_report(full,B)
    assert proof["verified_modeled_precipitation_site_not_measured"] is True
    assert proof["verified_calendar_recovery_prior"]["used_current_or_scored_labels"] is False
    assert p[V].attrs["source_role"]=="model_estimate"
    assert p[V].attrs["spatial_semantics"]=="point_estimate"
    assert p[V+"__recovered"].sum().item()==1
    np.testing.assert_array_equal(p.time_bounds,d.time_bounds)
    vary=d.copy(deep=True);vary[V].values[GAP-1]+=.47
    v=run(replace(c,sources=(EcoDataBundle(vary),)),graph(a,SITE,TAIL)).data.dataset
    assert (v[V]-p[V]).isel(time=GAP-1).item()==pytest.approx(.47)
    assert v[V].isel(time=GAP).item()==p[V].isel(time=GAP).item()
    netcdf(p,V)

@pytest.mark.parametrize("bad",["held","misphase","day-line","reused","stale-model","acceptance","two-gaps","not-modeled"])
def test_no_partial_or_protected_current_and_old_roles_are_not_interchanged(bad):
    c,d,ref=fixture();a=spec("raster_task.station.metpy_linear");c=refs(c,ref,a)
    ref=c.parameters["prior_resources"]["training_reference"]
    if bad=="held":ref=ref.assign_attrs(split="holdout")
    if bad=="day-line":ref=ref.assign_attrs(station_id="wrong-station",entity_id="wrong-station")
    if bad=="misphase":d.time_bounds.values[:]+=np.timedelta64(15,"m")
    if bad=="reused":ref=ref.assign_attrs(source_id=d.attrs["source_id"])
    if bad=="two-gaps":d[V].values[10]=np.nan
    if bad=="not-modeled":d=d.assign_attrs(source_role="measured")
    c=replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,"prior_resources":{"training_reference":ref}})
    if bad=="acceptance":
        with pytest.raises(ValueError,match="independent earlier measured"):
            execute_field_graph(graph(a,SITE,TAIL),platform_registry(),c,auto_bridge=False,phase="acceptance")
    elif bad=="stale-model":
        current=run(c,graph(a,SITE)).data.dataset
        with pytest.raises(ValueError):
            run(replace(c,sources=(EcoDataBundle(current),)),graph((TAIL[0],B,["source:0"],{})))
    else:
        with pytest.raises(ValueError):
            run(c,graph(a,SITE,TAIL))
