"""Project genuine model negatives at one verified physical level, not measured inputs."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import LAT,LON,TIME,operation,run

PHYS="pm25_mass_concentration"
UNITS="ug/m^3"


def context(seed):
    time=pd.Timestamp(TIME).tz_localize(None)
    geometry=xr.Dataset({"x":(("lat","lon"),np.ones((6,6)),dict(
        units=UNITS,data_kind="continuous",spatial_semantics="point_estimate",physical_variable=PHYS,
        temporal_semantics="instantaneous",time_basis="UTC"))},
        coords=dict(lat=LAT,lon=LON,time=time),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-pm-grid"))
    coords=[(LAT[i],LON[j]) for i in range(1,5) for j in range(1,5)]
    coords.extend([(LAT[0],LON[2]),(LAT[5],LON[2])])
    y,x=np.asarray(coords).T
    h=110+22*np.arange(len(x))+65*np.sin(.72*np.arange(len(x)))
    stations=pd.DataFrame(dict(latitude=y,longitude=x,z=h,elevation_unit="m",time=time,variable=PHYS,
        station_id=[f"measured-PM-{i}" for i in range(len(x))],
        unit=UNITS,split=["train"]*16+["test"]*2,qc_flag="VALID",
        value=np.random.default_rng(seed).lognormal(0,2.2,len(x))))
    stations.attrs.update(crs="EPSG:4326",time_basis="UTC",source_role="measured",source_id="separate-pm-campaign")
    return AlgorithmContext((EcoDataBundle(geometry),),"x","continuous",tuple(LAT),tuple(LON),
        observations=stations,model_constraints=dict(unit=UNITS,nonnegative=True),parameters=dict(
        target_grid=geometry.drop_vars("x"),target_z=[350.],vertical_unit="m",
        observation_time_basis="UTC",observation_crs="EPSG:4326"))


def test_nonnegative_uses_verified_unconstrained_pm_model_at_real_height_and_clock():
    c=context(4)
    a=operation("A","station.pykrige_ordinary3d",["source:0"])
    b=operation("B","raster_task.nonnegative",["A"])
    raw=run(replace(c,model_constraints=dict(unit=UNITS)),a)
    assert (raw.x.values<0).sum()>0
    actual=run(c,a,b)
    np.testing.assert_allclose(actual.x.values,np.maximum(raw.x.values[0],0))
    assert actual.z.item()==350. and actual.z.attrs["units"]=="m"
    assert actual.time.values==raw.time.values and actual.x.attrs["units"]==UNITS
    assert actual.x.attrs["spatial_semantics"]=="point_estimate"
    with pytest.raises(DAGError,match="explicitly nonnegative physical quantity"):
        run(replace(c,model_constraints=dict(unit=UNITS)),a,b)
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[150.,350.])),a,b)
    with pytest.raises(DAGError) as no_op:
        run(context(0),a,b)
    assert no_op.value.details["no_operation"]["reason_code"]=="EXACT_NONNEGATIVE_KRIGING_SNAPSHOT"
    assert no_op.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
