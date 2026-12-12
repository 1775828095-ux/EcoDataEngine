"""Non-counting preview: actual daily recovered single point is not a regional area anchor."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import log
from test_batch049_measured_calendar_month_recovery import inputs,V

A=("daily_recovered_native_station","reconstruction.daily_month_mean",["source:0"],{})
B=("physical_area_QP","downscale.qp",[A[0]],{})

def test_point_calendar_fills_actual_day_but_independent_qp_needs_bounded_rain_areas():
    app,_,c=inputs()
    _,_,changed=inputs(.31)
    c=replace(c,model_constraints={})
    a=run(c,graph(A)).data.dataset
    altered=run(replace(changed,model_constraints={}),graph(A)).data.dataset
    idx=int(np.flatnonzero(a[V+"__recovered"])[0])
    assert a.sizes["lat"]==a.sizes["lon"]==1 and a.time.size==29
    np.testing.assert_array_equal(a.time_bounds,app.time_bounds)
    d=float(abs(altered[V]-a[V]).max());assert abs(d-.31)<1e-9
    coords0=[float(app[dim].values[0]) for dim in ["lat","lon"]]
    y,x=[j+np.array([-.15,-.05,.05,.15]) for j in coords0]
    # Independent native field near the same original station, same variable
    # definition and exact real day, genuinely four distinct coarse areas.
    actual=a.isel(time=[idx]);time=actual.time.values
    dims=("time","lat","lon")
    unit=actual[V].attrs["units"];kind=actual[V].attrs["physical_variable"]
    lowY=(y[::2]+y[1::2])/2;lowX=(x[::2]+x[1::2])/2
    v0=np.array([[[3.21,3.67],[4.08,4.52]]])
    raw=xr.Dataset({V:(dims,v0,dict(actual[V].attrs,spatial_semantics="cell_mean",source_role="simulation")),
                    "time_bounds":actual.time_bounds.variable},
        coords=dict(time=actual.time,lat=lowY,lon=lowX),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent native regional rainfall area model",source_role="simulation"))
    start,end=actual.time_bounds.values[0]
    o=pd.DataFrame(dict(time=[str(time[0])+"Z"]*4,interval_start=[start]*4,interval_end=[end]*4,
              station_id=["S0","S1","S2","S3"],latitude=y,longitude=x[[0,3,1,2]],
              value=[3.10,3.50,4.25,4.44],variable=kind,unit=unit,source_role="measured",
              split="train",qc_flag="VALID"))
    o.attrs.update(time_basis="UTC",source_role="measured",temporal_semantics="interval_mean")
    select=("one_original_daily_label","bridge.select_time",[A[0]],{"timestamps":[str(time[0])]})
    try:
        run(replace(c,target_lat=tuple(y),target_lon=tuple(x),observations=o),
            graph(A,select,(B[0],B[1],[select[0]],{})))
    except ValueError as exc:
        s=str(exc)
        assert "缺少训练观测" not in s and any(k in s.lower() for k in ("dimension","unique","shape","coarse","requires","axes","grid","网格")),s
    else:
        raise AssertionError("The measured original singleton station cannot be treated as a regional area anchor")
    ready=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",tuple(y),tuple(x),observations=o,
                            model_constraints={"unit":unit,"nonnegative":True})
    out=run(ready,graph((B[0],B[1],["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(out.time_bounds,actual.time_bounds)
    np.testing.assert_allclose(out[V].values.reshape(1,2,2,2,2).mean(axis=(2,4)),v0,rtol=0,atol=1e-5)
    move=o.copy(deep=True);move.loc[2,"value"]+=.2
    v=run(replace(ready,observations=move),graph((B[0],B[1],["source:0"],{}))).data.dataset
    delta=float(abs(v[V]-out[V]).max());assert delta>.01
    netcdf(a,V);netcdf(out,V)
    log(case=60,unofficial_preview=True,A_only_original_point_delta=d,
        independent_complete_B_grid_and_measurements=True,B_measurement_delta=delta,NC=True)
