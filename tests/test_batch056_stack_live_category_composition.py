"""The full actual land composition can drive distinct typed feature channels."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch042_category_fractions_raster_nonnegative_noop import ctx,run,A,V

B="scale.semantic_stack"

def inputs():
    c=ctx()
    d=genuine_spatial_bounds(c.sources[0].dataset).isel(time=2).assign_attrs(workflow_field_name=V)
    target=genuine_spatial_bounds(xr.Dataset(coords=dict(lat=list(c.target_lat),lon=list(c.target_lon)),
        attrs=dict(crs="EPSG:4326",source_id="declared geometry only")))
    y,x=np.indices((len(c.target_lat),len(c.target_lon)))
    peer=xr.Dataset(dict(humidity=(("lat","lon"),37.+.47*y+.26*x+.07*y*x,
        dict(units="%",data_kind="continuous",temporal_semantics="instantaneous"))),
        coords=dict(lat=target.lat,lon=target.lon,time=d.time),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent UTC weather"))
    c=replace(c,sources=(EcoDataBundle(d),),auxiliaries=(peer,),parameters={**c.parameters,"target_grid":target})
    a=dict(id="A",algorithm=A,parents=["source:0"],parameters={})
    b=dict(id="B",algorithm=B,parents=["A"],parameters={})
    return c,d,peer,a,b

def test_executed_live_fraction_vector_typed_after_real_original_donor_and_readback():
    c,d,peer,a,b=inputs()
    start=run(c,a).data.dataset
    c=replace(c,variable="feature_stack",model_constraints={"output_unit":"1"})
    q=run(c,a,b).data.dataset
    keys=[f"{V}__fraction_{int(k)}" for k in start.category.values]
    assert q.feature.values.tolist()==[*keys,"humidity"]
    for code,k in zip(start.category.values,keys):
        np.testing.assert_array_equal(q[k],start[V].sel(category=code))
        assert q[k].attrs.get("category_code")==int(code)
        assert q[k].attrs.get("spatial_semantics")=="category_fraction_estimate"
    edit=d.copy(deep=True)
    edit[V].values[2,2]=8. if d[V].values[2,2]!=8. else 1.
    alt=run(replace(c,sources=(EcoDataBundle(edit),)),a,b).data.dataset
    assert float(abs(q.feature_stack-alt.feature_stack).max())>.4
    np.testing.assert_array_equal(q.humidity,alt.humidity)
    other=peer.copy(deep=True);other.humidity.values[1:3,1:3]+=.61
    mv=run(replace(c,auxiliaries=(other,)),a,b).data.dataset
    xr.testing.assert_equal(q[keys],mv[keys]); assert float(abs(mv.humidity-q.humidity).max())>.60
    _,payload=artifact(q,"verified-category-composition-features.nc","feature_stack")[0]
    with xr.open_dataset(BytesIO(payload)) as out:
        np.testing.assert_array_equal(out.feature_stack,q.feature_stack)
        np.testing.assert_array_equal(out.time,d.time)
        for name in keys: np.testing.assert_array_equal(out[name],q[name])

@pytest.mark.parametrize("fault,match",[
    ("multitime","singleton UTC"),("geometry","cannot move"),("clock","same actual UTC"),
    ("detached","nonspatial dimensions"),("duplicate","independent"),("holdout","unprotected"),
])
def test_cannot_invent_time_receiver_geometry_or_composition_lineage(fault,match):
    c,d,peer,a,b=inputs()
    if fault=="multitime":
        full=genuine_spatial_bounds(ctx().sources[0].dataset).assign_attrs(workflow_field_name=V)
        c=replace(c,sources=(EcoDataBundle(full),))
    if fault=="geometry":c=replace(c,target_lon=tuple(np.asarray(c.target_lon)+.001))
    if fault=="clock":c=replace(c,auxiliaries=(peer.assign_coords(time=d.time.values+np.timedelta64(1,"h")),))
    if fault=="duplicate":c=replace(c,auxiliaries=(peer.assign_attrs(source_id=d.attrs["source_id"]),))
    if fault=="holdout":c=replace(c,auxiliaries=(peer.assign_attrs(split="holdout"),))
    steps=(a,b)
    if fault=="detached":
        original=run(c,a).data.dataset
        c=replace(c,sources=(EcoDataBundle(original),));steps=(dict(b,parents=["source:0"]),)
    with pytest.raises(ValueError,match=match):
        run(replace(c,variable="feature_stack",model_constraints={"output_unit":"1"}),*steps)
