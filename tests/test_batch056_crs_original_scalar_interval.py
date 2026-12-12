"""A real projected model's original scalar interval survives spatial-only CRS warp."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch042_category_fractions_raster_nonnegative_noop import run

V="temperature"; T=np.datetime64("2025-06-02T03:00","ns"); H=np.timedelta64(1,"h")
A=dict(id="A",algorithm="bridge.reproject_crs",parents=["source:0"],parameters=dict(target_crs="EPSG:4326",resampling="bilinear"))
B=dict(id="B",algorithm="scale.semantic_stack",parents=["A"],parameters={})

def fixture():
    x,y=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True).transform(110.,31.)
    j,i=np.indices((8,8))
    var=dict(units="K",data_kind="continuous",spatial_semantics="grid_estimate",
             temporal_semantics="interval_mean",physical_variable="air_temperature")
    src=xr.Dataset({V:(("y","x"),276.+.48*j+.31*i+.028*i*j,var),"approved_time":(("edge",),[T,T+2*H])},
       coords=dict(y=y+7500.*np.arange(8),x=x+7500.*np.arange(8),time=T),
       attrs=dict(crs="EPSG:3857",spatial_x="x",spatial_y="y",workflow_field_name=V,
          source_id="native projected modeled temperature",time_basis="UTC"))
    src.time.attrs.update(timezone="UTC",bounds="approved_time")
    src.time.encoding["units"]=src.approved_time.encoding["units"]="hours since 2000-01-01"
    src.y.attrs.update(units="m",standard_name="projection_y_coordinate")
    src.x.attrs.update(units="m",standard_name="projection_x_coordinate")
    c=AlgorithmContext((EcoDataBundle(src),),V,"continuous")
    front=run(c,A).data.dataset
    assert front.attrs["crs"]=="EPSG:4326" and front[V].dims==("lat","lon")
    i,j=np.indices(front[V].shape)
    peer=xr.Dataset(dict(humidity=(("lat","lon"),40.+.36*i+.91*j,dict(var,units="%",physical_variable="relative_humidity")),
                        time_bounds=(("edge",),[T,T+2*H])),
        coords=dict(lat=front.lat,lon=front.lon,time=T),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent interval weather"))
    peer.time.attrs.update(timezone="UTC",bounds="time_bounds")
    return replace(c,variable="feature_stack",model_constraints={"output_unit":"1"},auxiliaries=(peer,),
                   target_lat=tuple(front.lat.values),target_lon=tuple(front.lon.values)),src,front,peer

def test_actual_original_custom_cf_interval_survives_crs_and_typed_stack():
    c,d,front,peer=fixture()
    assert front.time.attrs.get("bounds")=="approved_time"
    np.testing.assert_array_equal(front.approved_time,d.approved_time)
    out=run(c,A,B).data.dataset
    np.testing.assert_array_equal(out[V],front[V])
    shift=d.copy(deep=True);shift[V].values[2:6,2:6]+=1.23
    alt=run(replace(c,sources=(EcoDataBundle(shift),)),A,B).data.dataset
    assert float(abs(alt.feature_stack-out.feature_stack).max())>.2
    np.testing.assert_array_equal(alt.humidity,out.humidity)
    _,raw=artifact(out,"verified-pseudo-Mercator-original-interval.nc","feature_stack")[0]
    with xr.open_dataset(BytesIO(raw)) as file:
        np.testing.assert_array_equal(file[V],out[V]);np.testing.assert_array_equal(file.time,T)
        np.testing.assert_array_equal(file.time_bounds,d.approved_time)

@pytest.mark.parametrize("fault",["dangling","changed_peer","clock_not_utc","instant_peer"])
def test_warp_cannot_recover_incomplete_or_different_original_time_support(fault):
    c,d,_,peer=fixture()
    if fault=="dangling":c=replace(c,sources=(EcoDataBundle(d.drop_vars("approved_time")),))
    if fault=="clock_not_utc":
        d.time.attrs["timezone"]="America/New_York"
        c=replace(c,sources=(EcoDataBundle(d),))
    if fault=="changed_peer":peer.time_bounds.values[1]+=H
    if fault=="instant_peer":peer.humidity.attrs["temporal_semantics"]="instantaneous"
    with pytest.raises(ValueError,match="actual UTC intervals|identical actual UTC intervals"):
        run(c,A,B)
