"""Equal height numerals are not equivalent UTC levels at different datums."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_krige_nonnegative_height import context
from test_batch042_category_fractions_raster_nonnegative_noop import run

DATUM="WGS84 ellipsoidal height"; Z=350.
A="station.pykrige_universal3d"; O="station.pykrige_ordinary3d"; C="raster_task.spatial.xarray_cubic"; B="scale.semantic_stack"
V="temperature"

def bind(op=A):
    c=context(3)
    d=c.sources[0].dataset.rename({"x":V}).assign_attrs(workflow_field_name=V,vertical_datum=DATUM)
    d[V].attrs.update(units="K",physical_variable="air_temperature")
    table=c.observations.loc[c.observations.split=="train"].copy()
    table.variable="air_temperature"
    table.unit="K"
    table.value=275.+.0017*table.z.values+np.linspace(0,2,len(table))+.22*np.sin(np.arange(len(table)))
    table.attrs.update(vertical_datum=DATUM)
    lat,lon=d.lat.values[1:-1]+.007,d.lon.values[1:-1]-.009
    geom=xr.Dataset(coords=dict(lat=lat,lon=lon),attrs=dict(crs="EPSG:4326",vertical_datum=DATUM,source_id="explicit distinct horizontal plane"))
    iy,ix=np.indices((len(lat),len(lon)))
    aux=xr.Dataset(dict(humidity=(("lat","lon"),40.+.57*iy+.29*ix,dict(units="%",data_kind="continuous",temporal_semantics="instantaneous"))),
       coords=dict(lat=lat,lon=lon,time=d.time,z=xr.DataArray(Z,attrs=dict(units="m",vertical_datum=DATUM))),
       attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="separate original known meteorological elevation layer"))
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(aux)),observations=table,variable=V,
       parameters={**c.parameters,"target_grid":d.drop_vars(V),"raster_cubic_target_grid":geom,"cubic_target_grid":geom},
       target_lat=tuple(lat),target_lon=tuple(lon),model_constraints={"unit":"K"})
    a=dict(id="A",algorithm=op,parents=["source:0"],parameters={})
    m=dict(id="map",algorithm=C,parents=["A"],parameters={})
    b=dict(id="B",algorithm=B,parents=["map","source:1"],parameters={})
    return c,d,aux,a,m,b

@pytest.mark.parametrize("op",[A,O])
def test_actual_selected_datum_and_changed_A_original_station_drive_feature_values(op):
    c,_,h,a,m,b=bind(op)
    f=run(c,a,m).data.dataset
    c=replace(c,variable="feature_stack",model_constraints={"output_unit":"1"})
    res=run(c,a,m,b)
    z=res.data.dataset
    assert z.z.ndim==0 and z.z.values==Z and z.z.attrs["units"]=="m" and z.z.attrs["vertical_datum"]==DATUM
    assert "kriging_variance" not in z
    tab=c.observations.copy(deep=True);tab.loc[tab.index[7],"value"]+=1.27
    changed=run(replace(c,observations=tab),a,m,b).data.dataset
    np.testing.assert_array_equal(z[V],f[V]);np.testing.assert_array_equal(z.humidity,changed.humidity)
    assert float(abs(changed[V]-z[V]).max())>.04
    assert float(abs(changed.feature_stack-z.feature_stack).max())>.01
    _,p=artifact(z,"verified-selected-real-metre-plane.nc","feature_stack")[0]
    with xr.open_dataset(BytesIO(p)) as ds:
        np.testing.assert_array_equal(ds[V],z[V]); np.testing.assert_array_equal(ds.feature_stack,z.feature_stack)
        assert ds.z.attrs["vertical_datum"]==DATUM and ds.z.attrs["units"]=="m"
        np.testing.assert_array_equal(ds.time,h.time)

@pytest.mark.parametrize("fault,why",[
    ("datum","matching vertical datum|same actual height"),("hPa","scalar metre height"),
    ("missing","matching vertical datum"),("clock","same actual height|same instantaneous UTC"),
    ("held","protected"),("duplicate","distinct identified"),("two-heights","no implicit|one height|one actual"),
])
def test_false_coincident_datum_or_unselected_levels_remain_rejected(fault,why):
    c,d,h,a,m,b=bind()
    if fault=="datum":h.z.attrs["vertical_datum"]="EGM96 geoid height"
    if fault=="hPa":h.z.attrs["units"]="hPa"
    if fault=="missing":h.z.attrs.pop("vertical_datum")
    if fault=="clock":h=h.assign_coords(time=h.time.values+np.timedelta64(1,"h"))
    if fault=="held":h=h.assign_attrs(split="holdout")
    if fault=="duplicate":h=h.assign_attrs(source_id=d.attrs["source_id"])
    if fault=="two-heights":c=replace(c,parameters={**c.parameters,"target_z":[350.,520.]})
    with pytest.raises(ValueError,match=why):
        run(replace(c,variable="feature_stack",model_constraints={"output_unit":"1"},sources=(c.sources[0],EcoDataBundle(h))),a,m,b)
