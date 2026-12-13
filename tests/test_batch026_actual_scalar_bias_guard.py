"""Real A work and earlier disjoint supports do not manufacture a current series."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_raster_pchip_scoped_interval import hour, ctx as raster_context, VAR as RASTER_VAR
from test_workflow_spatial_gap49 import (ctx as krige_context, grid, time_stamp, stations, FINE,
                                         KRIGE_POINTS, STATION_OPTS)

SCALING="bias.xsdba_scaling"
EQM="bias.xsdba_eqm"
SINGLE=[
    (68,"raster_task.station.pykrige_ordinary",SCALING),
    (73,"station.pykrige_regression",SCALING),
    (78,"raster_task.spatial.nearest",EQM),
    (83,"raster_task.fusion.idw",EQM),
]


def context_factory(algorithm,stamp,offset):
    if algorithm=="station.pykrige_regression":
        raw=time_stamp(grid(FINE)).assign_coords(time=xr.DataArray(stamp,attrs=dict(time_basis="UTC")))
        raw.attrs.update(source_id="regression-original-same-support",time_basis="UTC")
        train=stations(KRIGE_POINTS)
        train["time"]=pd.to_datetime(np.repeat(stamp,len(train)),utc=True)
        train["value"]+=offset
        train.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
        cover=grid((0.,1.,2.)).assign_attrs(source_id="independent-terrain-026")
        cover.x.attrs.update(units="m",physical_variable="surface_altitude")
        return krige_context(raw,observations=train,auxiliaries=(cover,),parameters=STATION_OPTS),"x"
    raw=hour().isel(time=3)
    attrs=dict(raw.time.attrs)
    raw=raw.assign_coords(time=xr.DataArray(stamp,attrs=attrs))
    raw.time_bounds.values[:]=[stamp,stamp+np.timedelta64(1,"h")]
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2000-01-01"
    raw[RASTER_VAR].values[:]+=offset
    raw.attrs.update(source_id="same-original-raster-model-026")
    return raster_context(raw),RASTER_VAR


@pytest.mark.parametrize("ordinal,A,B",SINGLE)
def test_actual_scientific_snapshot_cannot_disguise_as_a_current_xsdba_series(ordinal,A,B):
    first=("native",A,["source:0"],{})
    completed=[]
    old=pd.date_range("2022-02-01T09:00:00",periods=24,freq="D")
    for i,day in enumerate(old):
        c,quantity=context_factory(A,day.to_datetime64(),.12*i+.19*np.sin(i*.57))
        actual=run(c,graph(first)).data.dataset
        assert actual[quantity].dims==("lat","lon")
        assert actual.time.dims==() and actual.time.values==day.to_datetime64()
        completed.append(actual[quantity])
    old_field=xr.concat(completed,dim="time").assign_attrs({**completed[0].attrs,"split":"train"})
    # Independent hypothetical measurements at the same coordinate positions.
    # They are deliberately point values; do not label them area observations.
    j=np.arange(len(old),dtype=float); xx,yy=np.meshgrid(old_field.lon.values,old_field.lat.values)
    scale0=float(old_field.values[0].mean())
    independent=old_field.copy(data=scale0+1.2+.07*j[:,None,None]+ .15*np.sin(j[:,None,None]*.17)
                              +.02*xx[None]+.03*yy[None])
    independent.attrs.update(spatial_semantics="point",source_role="measured",split="train")
    current=np.datetime64("2024-03-14T09:00:00","ns")
    c,quantity=context_factory(A,current,.87)
    snapshot=run(c,graph(first)).data.dataset
    assert snapshot[quantity].dims==("lat","lon") and snapshot.time.dims==() and snapshot.time.values==current
    assert old_field.time.values[-1]<snapshot.time.values
    if "time_bounds" in snapshot:
        np.testing.assert_array_equal(snapshot.time_bounds.values,
                                     np.array([current,current+np.timedelta64(1,"h")]))
    assert np.isfinite(snapshot[quantity]).all() and np.isfinite(old_field).all()
    changed,_=context_factory(A,current,1.4)
    moved=run(changed,graph(first)).data.dataset
    np.testing.assert_allclose(moved[quantity]-snapshot[quantity],.53,rtol=0,atol=1e-7)
    supplied=replace(c,parameters=dict(c.parameters,training_reference=independent,historical_simulation=old_field,
        calibration_source_id=snapshot.attrs["source_id"],nquantiles=10))
    with pytest.raises(ValueError,match="scalar UTC snapshot is not a time series"):
        run(supplied,graph(first,("B",B,["native"],{})))
    netcdf(snapshot,quantity)
