"""Daily native area means may feed monthly Detail only with identical real periods."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.raster_reconstruction_task import edges
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch035_median_gp_quality_time import known_day
from test_batch047_root_physical_pairs import VAR, ctx, log
from test_batch049_root_detail_with_safe_nearest_clock import A


def bounded(ds):
    for axis in ("lat","lon"):
        name=axis+"_bounds"
        zz=edges(ds[axis])
        ds[name]=((axis,"spatial_bounds"),np.column_stack([zz[:-1],zz[1:]]))
        ds[axis].attrs["bounds"]=name
    return ds


def set_months(ds, start, end):
    ds["time_bounds"]=(("time","bounds"),np.column_stack([start,end]))
    ds.time.attrs.update(bounds="time_bounds",time_basis="UTC",timezone="UTC")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return ds


def cases():
    daily=bounded(known_day("2024-02-01",90))
    daily.attrs.update(crs="EPSG:4326",source_id="original native daily modeled air temperature",time_basis="UTC")
    daily[VAR].attrs.update(spatial_semantics="cell_mean",temporal_semantics="interval_mean",units="K",
        physical_variable="air_temperature",physical_definition="bounded native area-mean air temperature")
    start=pd.date_range("2024-02-01",periods=3,freq="MS")
    end=start+pd.offsets.MonthBegin(1)
    ly=daily.lat.values;lx=daily.lon.values
    iy,ix=np.indices((len(ly),len(lx)))
    j,k=np.indices((len(ly)//2,len(lx)//2))
    month=np.arange(3)[:,None,None]
    def cube(y,x,v,who,role):
        return set_months(bounded(xr.Dataset({VAR:(("time","lat","lon"),v,dict(daily[VAR].attrs))},
            coords=dict(time=start,lat=y,lon=x),attrs=dict(daily.attrs,source_id=who,source_role=role))),start.values,end.values)
    coarse=cube(ly.reshape(-1,2).mean(1),lx.reshape(-1,2).mean(1),280.5+.46*j+.18*k+.23*month,
                "independent original native monthly coarse instrument","measured")
    fine=cube(ly,lx,280.1+.21*iy+.09*ix+.16*month+.09*np.sin(ix*iy),
              "separate clean native monthly fine anchors","model_estimate")
    peer=cube(ly,lx,281.2+.15*iy+.14*ix+.31*month+.15*np.cos(ix+.37*iy),
              "distinct original modeled monthly native companion","model_estimate")
    recipe=Reconstruction(fine,coarse,dict(variable=VAR,target_lat=tuple(ly),target_lon=tuple(lx),target_times=start.values))
    c=replace(ctx(daily),sources=(EcoDataBundle(daily),EcoDataBundle(peer)),target_lat=tuple(ly),target_lon=tuple(lx),
        parameters={"reconstruction":recipe})
    x=("monthly","temporal.xclim_statistics",["source:0"],dict(target_frequency="MS",statistic="mean",
       temporal_semantics="interval_mean",ape_complete_periods=True))
    b=(A[0],A[1],[x[0],"source:1"],A[3])
    return c,daily,peer,start,end,x,b


def test_021_complete_leap_year_months_are_real_native_detail_inputs():
    c,daily,peer,start,end,x,b=cases()
    actual=run(c,graph(x)).data.dataset
    result=run(c,graph(x,b)).data.dataset
    np.testing.assert_allclose(actual[VAR],daily[VAR].resample(time="MS").mean(),rtol=0,atol=1e-9)
    np.testing.assert_array_equal(result.time_bounds,np.column_stack([start,end]))
    rec=c.parameters["reconstruction"]
    np.testing.assert_allclose(rec.aggregate(result[VAR]),rec.coarse_values,atol=1e-9,rtol=0)
    moved=daily.copy(deep=True);moved[VAR].values[15,2,2]+=3.9
    shifted=run(replace(c,sources=(EcoDataBundle(moved),c.sources[1])),graph(x,b)).data.dataset
    response=(shifted[VAR]-result[VAR]).values
    delta=float(abs(response).max())
    assert delta>.07 and not response[1:].any()
    wrong=peer.copy(deep=True);wrong["time_bounds"].values[0,1]-=np.timedelta64(1,"D")
    with pytest.raises(ValueError,match="UTC interval endpoints"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(wrong))),graph(x,b))
    netcdf(result,VAR)
    log(case=21,real_month_day_counts=[29,31,30],A_only_K=delta,exact_measured_coarse=True,NC=True)
