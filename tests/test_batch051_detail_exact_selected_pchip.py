"""Scoped B51 #086: the archived actual epoch before own B target is essential."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope


@pytest.mark.parametrize("hourly",[False,True])
def test_086_real_detail_selected_original_UTC_then_direct_PCHIP_new_grid(hourly):
    c,d,t=detail_setup()
    if hourly:
        for layer in (*[x.dataset for x in c.sources],c.parameters["reconstruction"].fine,
                      c.parameters["reconstruction"].coarse):
            starts=layer.time.values
            layer[VAR].attrs["temporal_semantics"]="interval_mean"
            layer["time_bounds"]=(("time","edges"),np.stack([starts,starts+np.timedelta64(1,"h")],axis=1))
            layer.time.attrs["bounds"]="time_bounds"
            layer.time.encoding["units"]=layer.time_bounds.encoding["units"]="hours since 2000-01-01"
    q,destination=after_area(c,d,5,6)
    sel=("native_actual_epoch","bridge.select_time",["detail"],{"timestamps":[str(t[2])]})
    b=("B","raster_task.pchip",[sel[0]],{})
    basis=run(c,graph(A,sel)).data.dataset
    out=run(q,graph(A,sel,b)).data.dataset
    along_lat=PchipInterpolator(basis.lat,basis[VAR].isel(time=0),axis=0)(destination.lat.values)
    independent=PchipInterpolator(basis.lon,along_lat,axis=1)(destination.lon.values)
    np.testing.assert_allclose(out[VAR],independent,atol=1e-10,rtol=0)
    assert out.time.ndim==0 and out.time.values==t[2] and uses_unverified_centre_support(out,VAR)
    moved=run(change_one(q,d),graph(A,sel,b)).data.dataset
    delta=float(abs(out[VAR]-moved[VAR]).max())
    assert delta>.35
    fake=(sel[0],sel[1],sel[2],{"timestamps":[str(t[2]+np.timedelta64(3,"m"))]})
    assert scope(q,A,fake,b)["category"]=="input_contract"
    if hourly:
        np.testing.assert_array_equal(out.time_bounds,d.time_bounds.values[2])
    else:
        assert "time_bounds" not in out
        unapproved=replace(q,parameters={**q.parameters,"target_grid":destination.assign_attrs(split="holdout")})
        assert scope(unapproved,A,sel,b)["category"]=="input_contract"
        large=xr.Dataset(coords=dict(lat=np.linspace(float(destination.lat[0]),float(destination.lat[-1]),365),
                          lon=np.linspace(float(destination.lon[0]),float(destination.lon[-1]),362)),attrs=dict(destination.attrs))
        big=replace(q,target_lat=tuple(large.lat.values),target_lon=tuple(large.lon.values),
                    parameters={**q.parameters,"target_grid":large})
        assert "bounded work tile" in scope(big,A,sel,b)["reason"]
    with xr.open_dataset(BytesIO(artifact(out,"true-pchip-actual-epoch.nc",VAR)[0][1])) as archived:
        np.testing.assert_array_equal(archived[VAR],out[VAR]);assert archived.time.values==t[2]
        if hourly:
            np.testing.assert_array_equal(archived.time_bounds,out.time_bounds)
    log(case=86,actual_A_only_B_delta_K=delta,independent_PCHIP_oracle=True,actual_bounded_hour=hourly,netcdf=True)
