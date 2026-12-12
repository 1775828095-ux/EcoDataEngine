"""A computed calendar monthly mean is not an instant inside the month."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import hour, ctx, VAR


def test_actual_leap_calendar_stats_keep_existing_cf_months_but_cannot_change_to_instants():
    d=hour(90)
    t=pd.date_range('2024-02-01','2024-04-30',freq='D').values
    d=d.assign_coords(time=t)
    d['time_bounds']=(('time','edges'),np.column_stack([t,t+np.timedelta64(1,'D')]))
    d.time.attrs.update(time_basis='UTC',timezone='UTC',bounds='time_bounds')
    c=replace(ctx(d),parameters={'raster_target_times':['2024-02-15T00:00','2024-03-16T00:00']})
    p=UnifiedAlgorithmPipeline(platform_registry())
    a=dict(id="mean",algorithm="temporal.xclim_statistics",parents=["source:0"],
           parameters={"target_frequency":"MS","statistic":"mean","ape_complete_periods":True})
    b=dict(id="false",algorithm="temporal.raster_linear",parents=["mean"],parameters={})
    def run(*ns):
        return p.run_graph(c,dict(nodes=list(ns),output=ns[-1]['id']),
            auto_bridge=False,allow_method_replanning=False).data.dataset
    out=run(a)
    np.testing.assert_allclose(out[VAR],d[VAR].resample(time="MS").mean(),rtol=0,atol=1e-9)
    np.testing.assert_array_equal(np.diff(out.time_bounds.values,axis=1)[:,0],np.array([29,31,30]).astype('timedelta64[D]'))
    with pytest.raises(DAGError,match="cannot move actual Xclim period statistics"):
        run(a,b)
    selection=dict(id="known",algorithm="bridge.select_time",parents=["mean"],
                   parameters={"timestamps":[str(out.time.values[i]) for i in (0,2)]})
    exact=run(a,selection);wanted=out.isel(time=[0,2])
    np.testing.assert_array_equal(exact.time_bounds,wanted.time_bounds)
    raw,_,_=export_dataset_as(exact,"actual_locked_calendar_months","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as reopened:
        xr.testing.assert_equal(reopened[VAR],wanted[VAR])
        xr.testing.assert_equal(reopened.time_bounds,wanted.time_bounds)
        assert reopened.time.attrs["bounds"]=="time_bounds"
