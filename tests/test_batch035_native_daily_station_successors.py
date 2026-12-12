"""Actual modeled daily values retain geometry, bounded clock, units and fit trace."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle

V="precipitation"
FF="reconstruction.daily_ffill"
LI="reconstruction.daily_linear"
NE="reconstruction.daily_nearest"


def node(identifier,alg,parent,**opts):
    return dict(id=identifier,algorithm=alg,parents=[parent],parameters=opts)


def model(*,grid=False):
    ts=pd.date_range("2024-02-01",periods=29,freq="D")
    y=[34.,35.] if grid else [34.2]
    x=[-120.,-119.] if grid else [-119.8]
    f=np.broadcast_to((.3+np.arange(29)*.1)[:,None,None],(29,len(y),len(x))).copy()
    f[7]=np.nan
    raw=xr.Dataset({V:(("time","lat","lon"),f,dict(units="mm/day",data_kind="continuous",
                 spatial_semantics="grid_estimate" if grid else "point",source_role="model_estimate",
                 temporal_semantics="accumulation",physical_variable="precipitation_amount",time_basis="UTC",
                 physical_definition="Modeled 24h bounded UTC precipitation")),
       "time_bounds":(("time","bounds"),np.column_stack([ts.values,(ts+pd.Timedelta(days=1)).values]))},
       coords=dict(time=ts,lat=y,lon=x),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate",
              source_id="controlled-real-bounded-native-model",**({} if grid else {"station_id":"coast-1"})))
    raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2024-01-01"
    geo=xr.Dataset(coords=dict(lat=34.2,lon=-119.8),attrs=dict(crs="EPSG:4326",station_id="coast-1",
                  source_role="measured",source_id="independent-verified-station-location-only"))
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",parameters=dict(verified_station_target=station_target_from_dataset(geo)))
    return raw,c


def run(c,*nodes):
    p=UnifiedAlgorithmPipeline(platform_registry())
    g=dict(nodes=list(nodes),output=nodes[-1]["id"])
    return p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False).data.dataset


def test_actual_ffill_selection_keeps_selected_real_mask_and_missing_site_value():
    d,c=model();dates=d.time.values[[2,7,13]]
    c=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,dates))))
    a,b=node("a",FF,"source:0"),node("b","temporal.raster_nearest","a")
    y=run(c,a,b)
    assert y[V].attrs["recovery_mask"]==V+"__recovered"
    np.testing.assert_array_equal(y[V+"__recovered"].values.ravel(),[0,1,0])
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.sel(time=dates))
    v=d.copy(deep=True);v[V].values[6]+=.62
    y2=run(replace(c,sources=(EcoDataBundle(v),)),a,b)
    np.testing.assert_allclose((y2[V]-y[V]).values.ravel(),[0,.62,0])
    shifted=replace(c,parameters=dict(c.parameters,raster_target_times=[str(dates[1]+np.timedelta64(6,"h"))]))
    with pytest.raises(DAGError,match="cannot move an interval"):
        run(shifted,a,b)
    with xr.open_dataset(BytesIO(y.to_netcdf())) as back:
        np.testing.assert_array_equal(back[V+"__recovered"],y[V+"__recovered"])
        np.testing.assert_array_equal(back.time_bounds,y.time_bounds)


def test_actual_repaired_daily_rain_contributes_explicit_depth_to_whole_calendar_month():
    d,c=model();a=node("a",LI,"source:0")
    b=node("b","temporal.semantic","a",target_time_frequency="MS")
    y=run(replace(c,model_constraints={"output_unit":"mm"}),a,b)
    observed_A=run(c,a)
    assert y[V].attrs["units"]=="mm" and y[V].attrs["source_role"]=="model_estimate"
    assert "recovery_mask" not in y[V].attrs
    assert y[V].item()==pytest.approx(observed_A[V].sum().item())
    assert y.daily_linear_estimated_day_count.item()==1 and y.daily_linear_retained_day_count.item()==28
    np.testing.assert_array_equal(y.time_bounds.values, np.array([["2024-02-01","2024-03-01"]],dtype="datetime64[ns]"))
    draft=d.copy(deep=True);draft[V].values[6]+=.8
    qq=run(replace(c,sources=(EcoDataBundle(draft),),model_constraints={"output_unit":"mm"}),a,b)
    assert qq[V].item()-y[V].item()==pytest.approx(1.2)
    with xr.open_dataset(BytesIO(y.to_netcdf())) as back:
        np.testing.assert_array_equal(back.daily_linear_filled_utc_day,y.daily_linear_filled_utc_day)
    with pytest.raises(DAGError,match="calendar-month"):
        run(replace(c,model_constraints={"output_unit":"mm/day"}),a,b)
    incomplete=d.isel(time=slice(1,None))
    with pytest.raises(DAGError,match="complete original bounded UTC calendar months"):
        run(replace(c,sources=(EcoDataBundle(incomplete),),model_constraints={"output_unit":"mm"}),a,b)


def test_nonnegative_model_projection_preserves_calendar_unknowns_and_does_not_modify_gauges():
    d,c=model(grid=True)
    c=replace(c,model_constraints={"nonnegative":True})
    d[V].values[6,0,0]=-.9
    a=node("a","raster_task.nonnegative","source:0")
    x=node("site","bridge.station_series","a",series_kind="daily_precipitation")
    b=node("b",NE,"site")
    h=run(c,a)
    assert h[V].isel(time=7).isnull().all().item()
    np.testing.assert_allclose(h[V],np.maximum(d[V],0.),equal_nan=True)
    y=run(c,a,x,b)
    assert y[V].isel(time=7).item()==0.
    alt=d.copy(deep=True);alt[V].values[6,0,0]=.7
    qq=run(replace(c,sources=(EcoDataBundle(alt),)),a,x,b)
    assert qq[V].isel(time=7).item()==pytest.approx(.7)
    actual=d.copy(deep=True).assign_attrs(source_role="measured")
    with pytest.raises(DAGError,match="declared original model provenance"):
        run(replace(c,sources=(EcoDataBundle(actual),)),a,x,b)
    with pytest.raises(DAGError,match="explicitly nonnegative"):
        run(replace(c,model_constraints={}),a,x,b)
