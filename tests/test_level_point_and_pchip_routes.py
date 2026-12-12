"""Selected heights are support coordinates, not disposable array axes."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_selected_kriging_level_consumers import HEIGHT, O3, U3, base, readback
from test_workflow_spatial_gap49 import FINE, TIME

TARGET=(.38,.73,1.12,1.54)


def _point_geometry(parent, lat, lon):
    return xr.Dataset({"x":("point",np.arange(lat.size,dtype=float),dict(parent.x.attrs))},
        coords=dict(point=np.arange(lat.size),lat=("point",lat.ravel()),lon=("point",lon.ravel()),time=parent.time),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="declared-query-points"))


def test_actual_paired_3d_points_grid_only_in_the_same_explicit_height_and_new_target_footprint():
    c,train=base(TARGET)
    raw=c.sources[0].dataset
    yy,xx=np.meshgrid(np.linspace(.20,1.80,6),np.linspace(.20,1.80,6),indexing="ij")
    yy[1:-1,1:-1]+=.01*np.sin(np.arange(16).reshape(4,4))
    source=_point_geometry(raw,yy,xx)
    c=replace(c,sources=(EcoDataBundle(source),),parameters=dict(c.parameters,paired_target=True))
    a=operation("A",U3,["source:0"])
    b=operation("B","bridge.points_to_grid",["A"],method="linear")
    actual=run(c,a)
    assert actual.x.shape==(1,36) and actual.x.dims==("z","point")
    final=run(c,a,b)
    assert final.x.shape==(4,4) and final.x.attrs["spatial_semantics"]=="grid_estimate"
    readback(final)
    changed=train.copy();changed.loc[0,"value"]+=4.
    assert abs(run(replace(c,observations=changed),a,b).x-final.x).max().item()>.08
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)
    same=_point_geometry(raw,*np.meshgrid(TARGET,TARGET,indexing="ij"))
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(c,sources=(EcoDataBundle(same),)),a,b)
    with pytest.raises(DAGError,match="inside its actual sampled footprint"):
        run(replace(c,target_lat=(.1,*TARGET)),a,b)
    with pytest.raises(DAGError,match="actual upstream execution record"):
        run(replace(c,sources=(EcoDataBundle(actual),)),dict(b,parents=["source:0"]))
    conflict=source.assign_coords(pressure=xr.DataArray(875.,attrs={"units":"hPa","standard_name":"air_pressure"}))
    with pytest.raises(DAGError,match="cannot also declare a pressure level"):
        run(replace(c,sources=(EcoDataBundle(conflict),)),a,b)


def test_selected_ordinary_3d_level_pchip_preserves_exact_height_without_identity_or_extrapolation():
    c,train=base(TARGET)
    a=operation("A",O3,["source:0"])
    b=operation("B","raster_task.pchip",["A"])
    result=run(c,a,b)
    assert result.x.attrs["spatial_semantics"]=="grid_estimate"
    readback(result)
    varied=train.copy();varied.loc[0,"value"]+=4.
    assert abs(run(replace(c,observations=varied),a,b).x-result.x).max().item()>.05
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(c,target_lat=FINE,target_lon=FINE),a,b)
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(c,target_lat=(.1,*TARGET)),a,b)


def test_existing_scoped_core_cubic_remaps_horizontally_without_slicing_the_z_axis():
    native=np.linspace(.2,1.8,6)
    c,train=base(native)
    from test_workflow_spatial_gap49 import grid, time_stamp
    bigger=time_stamp(grid(native,shift=4))
    c=replace(c,sources=(EcoDataBundle(bigger),),parameters=dict(c.parameters,
        target_grid=bigger.drop_vars("x"),cubic_target_grid=xr.Dataset(
            coords=dict(lat=list(TARGET),lon=list(TARGET)),attrs={"crs":"EPSG:4326"})))
    a=operation("A",U3,["source:0"])
    b=operation("B","spatial.xarray_cubic",["A"])
    result=run(c,a,b)
    assert result.x.shape==(1,4,4)
    edited=train.copy();edited.loc[0,"value"]+=4.
    assert abs(run(replace(c,observations=edited),a,b).x-result.x).max().item()>.05
    pair,_=artifact(result,"cubic-height.nc","x")
    with xr.open_dataset(BytesIO(pair[1])) as f:
        assert f.z.dims==("z",) and f.z.item()==HEIGHT and f.z.attrs["units"]=="m"
        assert np.asarray(f.time.values,dtype="datetime64[ns]")==TIME
    multi=run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)
    np.testing.assert_array_equal(multi.z,[HEIGHT,450.])
