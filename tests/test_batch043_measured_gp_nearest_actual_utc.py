"""Real UTC-by-UTC residual fits support distinct bounded nearest estimates, not GP variance transfer."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch035_median_gp_quality_time import _native_gp_frames,VAR
from test_batch041_verified_raster_utc_noops import execute,node


def test_nearest_consumes_the_actual_separately_fitted_source_hour_with_explicit_new_target():
    c,d,obs=_native_gp_frames()
    for axis in ("lat","lon"):
        values=d[axis].values
        d[axis+"_bounds"]=((axis,"bnds"),values[:,None]+(values[1]-values[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    c=replace(c,sources=(EcoDataBundle(d),),parameters=dict(c.parameters,target_grid=d[["lat_bounds","lon_bounds"]]))
    a=node("A","fusion.gp_residual","source:0")
    t=d.time.values
    q=t[2]+np.timedelta64(16,"m")
    k="raster_successor_target_timestamps"
    b=node("B","baseline.temporal_nearest","A",**{k:[str(q)]})
    inside=execute(c,a,b)
    y=inside.data.dataset
    actual=execute(c,a).data.dataset
    np.testing.assert_array_equal(y[VAR].values[0],actual[VAR].values[2])
    assert "residual_gp_std" not in y
    assert any(n["outputs"]["field"]["metadata"]["report"]["conditional_gp_sigma_transferred"] is False
               for n in inside.report["trace"] if n["operation"]==b["algorithm"])
    moved=obs.copy(deep=True);moved.loc[12,"value"]+=.78
    z=execute(replace(c,observations=moved),a,b).data.dataset
    assert float(abs(z[VAR]-y[VAR]).max())>.05
    after=obs.copy(deep=True);after.loc[18,"value"]+=1.1
    u=execute(replace(c,observations=after),a,b).data.dataset
    np.testing.assert_array_equal(u[VAR],y[VAR])
    f,_=artifact(y,"observed-GP-hour-as-nearest-donor.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as re:
        np.testing.assert_array_equal(re[VAR],y[VAR])
        np.testing.assert_array_equal(re.baseline_nearest_anchor_time,[t[2]])
        np.testing.assert_array_equal(re.lat_bounds,d.lat_bounds)
    with pytest.raises(DAGError,match="bracketed"):
        execute(c,a,dict(b,parameters={k:[str(t[-1]+np.timedelta64(1,"h"))]}))
    with pytest.raises(DAGError,match="actual verified"):
        execute(replace(c,sources=(EcoDataBundle(actual),)),dict(b,parents=["source:0"]))
    geometry=c.parameters["target_grid"].copy(deep=True)
    geometry.lat_bounds.values[:]+=.01
    different=replace(c,parameters=dict(c.parameters,target_grid=geometry))
    with pytest.raises(DAGError,match="native UTC cohort evidence"):
        execute(different,a,b)
    wrong=obs.copy(deep=True);wrong.loc[12,"time"]=pd.Timestamp(t[2])+pd.Timedelta(minutes=6)
    with pytest.raises(DAGError,match="exact UTC epoch"):
        execute(replace(c,observations=wrong),a,b)
