"""B40 #046 with actual bounded monthly Visible anchors, then known quarter weights."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_median_gp_quality_time import known_day,ctx,VAR


def test_046_two_complete_month_mean_parents_then_visible_then_real_q1():
    fine=known_day("2025-01-01",120)
    fine[VAR].attrs.update(physical_definition="Complete native calendar-day air-temperature means at model centres",spatial_semantics="grid_estimate")
    f_y,f_x=fine.lat.values,fine.lon.values
    coarse_y=np.linspace(float(f_y[0])-.03,float(f_y[-1])+.04,4)
    coarse_x=np.linspace(float(f_x[0])-.04,float(f_x[-1])+.032,4)
    coarse=fine.interp(lat=coarse_y,lon=coarse_x,kwargs={"fill_value":"extrapolate"}).copy(deep=True)
    coarse[VAR].values+=.85+.16*np.sin(np.arange(120)[:,None,None]*.24)
    coarse.attrs.update(source_id="physically-independent-coarse-monthly-model")
    assert fine.attrs["source_id"]!=coarse.attrs["source_id"]
    dates=fine.time.values[[0,31,59,90]]
    fy=tuple((f_y[:-1]+f_y[1:])/2)
    fx=tuple((f_x[:-1]+f_x[1:])/2)
    base=replace(ctx(fine),sources=(EcoDataBundle(fine),EcoDataBundle(coarse)),target_lat=fy,target_lon=fx,
                 parameters={"raster_target_times":list(map(str,dates))},model_constraints={"unit":"K","output_unit":"K"})
    m={"statistic":"mean","target_frequency":"MS","ape_complete_periods":True}
    aa=("nativefine","temporal.xclim_statistics",["source:0"],m)
    bb=("nativecoarse","temporal.xclim_statistics",["source:1"],m)
    a=("A","fusion.visible_anchor_residual",["nativefine","nativecoarse"],dict(fine_index=0,residual_strength=.7))
    b=("B","temporal.semantic_resample",["A"],{"target_time_frequency":"QS"})
    visible=run(base,graph(aa,bb,a)).data.dataset
    out=run(base,graph(aa,bb,a,b)).data.dataset
    bounds=np.asarray([["2025-01-01","2025-04-01"]],dtype="datetime64[ns]")
    np.testing.assert_array_equal(out.time_bounds,bounds)
    np.testing.assert_allclose(out[VAR].values[0],(visible[VAR].values[:3]*np.array([31,28,31])[:,None,None]).sum(axis=0)/90.,atol=1.e-9,rtol=0)
    raw=fine.copy(deep=True);raw[VAR].values[44]+=2.8
    moved=run(replace(base,sources=(EcoDataBundle(raw),base.sources[1])),graph(aa,bb,a,b)).data.dataset
    np.testing.assert_allclose(moved[VAR]-out[VAR],.7*2.8/90,atol=1.e-8,rtol=0)
    true_second=coarse.copy(deep=True);true_second[VAR].values[68]+=2.1
    peer_moved=run(replace(base,sources=(base.sources[0],EcoDataBundle(true_second))),graph(aa,bb,a,b)).data.dataset
    np.testing.assert_allclose(peer_moved[VAR]-out[VAR],.3*2.1/90,atol=1.e-8,rtol=0)
    invalid=replace(base,parameters={"raster_target_times":list(map(str,dates+np.timedelta64(12,"h")))})
    with pytest.raises(ValueError,match="original UTC month labels"):
        run(invalid,graph(aa,bb,a,b))
    netcdf(out,VAR)
