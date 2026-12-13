"""Residual and MetPy consume a real selected Kriging plane only on sound support."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset
from test_areal_support_boundaries import operation, run
from test_selected_kriging_level_consumers import HEIGHT, O3, base, readback
from test_workflow_spatial_gap49 import CAL_POINTS, FINE, TIME, stations


def measured(frame, *, name="disjoint-gauges", file_round_trip=False):
    frame=frame.copy()
    if isinstance(frame.time.dtype,pd.DatetimeTZDtype):
        frame["time"]=frame.time.map(lambda value:value.isoformat())
    raw=table_dataset(frame,crs="EPSG:4326").assign_attrs(source_id=name,source_role="measured",
        temporal_semantics="instantaneous",time_basis="UTC",vertical_unit="m",ecodata_resource_for="A-grid")
    if file_round_trip:
        with xr.open_dataset(BytesIO(raw.to_netcdf())) as reopened:
            raw=reopened.load()
    return checked_observation_parent(raw,field_metadata={})


def test_residual_selected_kriging_plane_requires_separate_matching_scoped_measured_heights():
    c,train=base()
    c=replace(c,sources=(EcoDataBundle(c.sources[0].dataset.assign_attrs(source_id="A-grid")),))
    gauges=stations(CAL_POINTS,prefix="B-new").assign(z=HEIGHT,elevation_unit="m")
    def bind(table, *, name="disjoint-gauges", file_round_trip=False):
        return replace(c,sources=(c.sources[0],EcoDataBundle(measured(table,name=name,file_round_trip=file_round_trip))))
    checked=bind(gauges,file_round_trip=True)
    actual_parent=checked.sources[1].dataset
    assert np.all(actual_parent.z.values==HEIGHT) and actual_parent.attrs["source_id"]=="disjoint-gauges"
    a=operation("A",O3,["source:0"])
    b=operation("B","fusion.residual",["A","source:1"])
    first=run(checked,a)
    product=run(checked,a,b)
    readback(product)
    assert "kriging_variance" in first and "kriging_variance" not in product
    np.testing.assert_allclose(product.background_value,first.x.sel(z=HEIGHT))
    alt=train.copy();alt.loc[0,"value"]+=5.
    changed_a=run(replace(checked,observations=alt),a,b)
    assert abs(product.x-changed_a.x).max().item()>.03
    changed_b=run(bind(gauges.assign(value=gauges.value+2.)),a,b)
    np.testing.assert_allclose(changed_b.x-product.x,2.,atol=1e-8,rtol=0)
    held=gauges.iloc[[0]].assign(split="test",value=1.e6,z=-1.e4,elevation_unit="hPa")
    isolated=run(bind(pd.concat([gauges,held],ignore_index=True)),a,b)
    xr.testing.assert_allclose(isolated.x,product.x)

    invalids=[
        (bind(gauges.assign(z=HEIGHT+1.)),"same explicit physical height"),
        (bind(gauges.drop(columns="z")),"same explicit physical height"),
        (bind(gauges.assign(elevation_unit="hPa")),"same explicit physical height"),
        (bind(gauges.assign(time=gauges.time+pd.Timedelta(hours=1))),"at every actual upstream grid instant"),
        (bind(gauges,name="A-grid"),"distinct, identified independent"),
        (bind(gauges.assign(station_id=list(train.station_id.iloc[:len(gauges)]))),"IDs/locations overlap"),
        (replace(checked,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),"no implicit layer selection"),
    ]
    unscoped=actual_parent.copy(deep=True)
    unscoped.attrs.pop("workflow_measured_station_parent")
    invalids.append((replace(c,sources=(c.sources[0],EcoDataBundle(unscoped))),"scoped independent measured station port"))
    for incoming,reason in invalids:
        with pytest.raises(DAGError,match=reason):
            run(incoming,a,b)


def test_same_explicit_metre_level_feeds_distinct_metpy_centres_but_not_pressure_or_area():
    target=(.4,.81,1.17,1.63)
    c,train=base(target)
    a=operation("A",O3,["source:0"])
    b=operation("B","raster_task.station.metpy_linear",["A"])
    answer=run(c,a,b)
    readback(answer)
    assert answer.x.attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(answer.lat,target)
    alt=train.copy();alt.loc[0,"value"]+=5.
    changed=run(replace(c,observations=alt),a,b)
    assert abs(answer.x-changed.x).max().item()>.05
    with pytest.raises(DAGError,match="already on target grid"):
        run(replace(c,target_lat=FINE,target_lon=FINE),a,b)
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)
    area=operation("B","spatial.regrid.conservative",["A"])
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(c,a,area)
    raw=c.sources[0].dataset
    pressure=raw.x.expand_dims(pressure=[1000.,900.,800.])
    pressure.pressure.attrs.update(standard_name="air_pressure",units="hPa")
    vertical=operation("A","vertical.metpy",["source:0"],vertical_coordinate="pressure",target_levels=[875.])
    with pytest.raises(DAGError,match="Finite 2D lat/lon field required"):
        run(replace(c,sources=(EcoDataBundle(raw.assign(x=pressure)),)),vertical,b)
