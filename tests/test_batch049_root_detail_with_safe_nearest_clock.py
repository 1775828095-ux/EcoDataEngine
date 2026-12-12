"""New requests are model estimates within true detail donor clock, not observations."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch047_root_physical_pairs import log,temp,ctx,VAR

A=("detail","fusion.spatiotemporal_detail",["source:0","source:1"],{"fine_index":0,"detail_strength":.8})
B=("requested_nearest","temporal.raster_nearest",["detail"],{})


def sample():
    full=temp("2025-06-02T00",8,point=True)
    full[VAR].attrs.update(spatial_semantics="cell_mean")
    fine=full.isel(time=[0,2,4,6,7]).copy(deep=True)
    t=full.time.values; wanted=t[1:7]
    y=full.lat.values.reshape(3,2).mean(1);x=full.lon.values.reshape(3,2).mean(1)
    iy,ix=np.indices((3,3)); coarsevalues=281.9+.41*iy+.23*ix+.03*iy*ix+.41*np.sin(np.arange(len(t))[:,None,None]*.43)
    coarse=xr.Dataset({VAR:(("time","lat","lon"),coarsevalues,dict(full[VAR].attrs))},
        coords=dict(time=t,lat=y,lon=x),attrs=dict(full.attrs,source_role="measured",source_id="independent native coarse"))
    coarse.time.attrs.update(time_basis="UTC",timezone="UTC")
    df=full.isel(time=slice(1,-1)).copy(deep=True)
    peer=df.copy(deep=True).assign_attrs(source_id="visible coarse proxy",source_role="model_estimate")
    peer[VAR].values[:]=np.repeat(np.repeat(coarsevalues[1:-1],2,axis=1),2,axis=2)
    lat=tuple(df.lat.values);lon=tuple(df.lon.values)
    recipe=Reconstruction(fine,coarse,dict(variable=VAR,target_lat=lat,target_lon=lon,target_times=wanted))
    context=replace(ctx(df),sources=(EcoDataBundle(df),EcoDataBundle(peer)),target_lat=lat,target_lon=lon,parameters={"reconstruction":recipe})
    return context,df,wanted


def test_049_integrated_detail_into_verified_new_nearest_utc_points():
    c,d,t=sample()
    request=t[[0,2,3]]+np.timedelta64(17,"m")
    c=replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,request))})
    before=run(c,graph(A)).data.dataset
    valid=run(c,graph(A,B)).data.dataset
    np.testing.assert_array_equal(valid.time.values,request)
    np.testing.assert_array_equal(valid.detail_nearest_native_utc_donor,t[[0,2,3]])
    np.testing.assert_allclose(valid[VAR].values,before[VAR].values[[0,2,3]],atol=1e-10,rtol=0)
    assert valid[VAR].attrs["source_role"]=="model_estimate" and valid[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert "time_bounds" not in valid and valid[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    edited=d.copy(deep=True);edited[VAR].values[2,2,2]+=.98
    a_only=replace(c,sources=(EcoDataBundle(edited),c.sources[1]))
    shifted=(run(a_only,graph(A,B)).data.dataset[VAR]-valid[VAR]).values
    delta=float(abs(shifted).max());assert delta>.4
    np.testing.assert_array_equal(shifted[[0,2]],0.)
    outside=replace(c,parameters={**c.parameters,"raster_target_times":[str(request[0]-np.timedelta64(15,"D"))]})
    with pytest.raises(ValueError,match="bracketing all requested instants"):
        run(outside,graph(A,B))
    with pytest.raises(ValueError,match="live detail result"):
        run(replace(c,sources=(EcoDataBundle(before),)),graph((B[0],B[1],["source:0"],{})))
    with xr.open_dataset(BytesIO(artifact(valid,"verified-detail-nearest.nc",VAR)[0][1])) as nc:
        np.testing.assert_array_equal(nc[VAR],valid[VAR]);np.testing.assert_array_equal(nc.time,valid.time)
        np.testing.assert_array_equal(nc.detail_nearest_native_utc_donor,valid.detail_nearest_native_utc_donor)
    log(case=49,numeric=True,actual_A_only_value_moves_B=delta,wrong_fifteen_days_refused=True,netcdf=True)
