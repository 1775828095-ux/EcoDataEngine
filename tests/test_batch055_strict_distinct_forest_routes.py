from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured
from test_batch025_native_hourly_grid_recovery import native


def test_weather_to_background_is_a_numeric_forecast_and_not_new_raw_observations():
    c,d,o,f,_=rf()
    a=("A","fusion.station_rf_weather",["source:0"],{})
    b=("B","fusion.station_rf_background",["A"],{})
    raw=measured(d)
    name="rf_background_independent_station_observations"
    def ctx(first,second):
        return replace(c,observations=first,parameters={**c.parameters,name:second})
    actual=run(ctx(o,raw),graph(a,b))
    z=actual.data.dataset
    assert backend_report(actual,b[1])["actual_upstream_background_model"]==a[1]
    x=o.copy(deep=True);x.loc[6:11,"value"]+=.91
    y=raw.copy(deep=True);y.loc[4:10,"value"]+=.88
    assert float(abs(z[V]-run(ctx(x,raw),graph(a,b)).data.dataset[V]).max())>.025
    assert float(abs(z[V]-run(ctx(o,y),graph(a,b)).data.dataset[V]).max())>.025
    with pytest.raises(ValueError,match="exact-UTC"):
        run(ctx(o,raw.assign(time=raw.time+pd.Timedelta(minutes=18))),graph(a,b))
    raw.loc[0,"station_id"]=o.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(ctx(o,raw),graph(a,b))
    netcdf(z,V)


@pytest.mark.parametrize("group",["background","joint"])
def test_exact_actual_utc_selected_recovery_preserves_role_and_matched_measurements(group):
    raw=native().drop_vars("uncertainty");v="x"
    point=raw.time.values[2]
    a=("A","baseline.temporal_linear",["source:0"],{})
    s=("hour","bridge.select_time",["A"],dict(timestamps=[str(point)]))
    b=("B","fusion.station_rf_"+group,["hour"],{})
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(raw.lat.values),tuple(raw.lon.values),model_constraints={"unit":"K"})
    pre=run(c,graph(a,s)).data.dataset
    assert int(pre.x__recovered.sum())==16
    yy,xx=np.meshgrid(np.linspace(float(raw.lat[0])+.05,float(raw.lat[-1])-.05,4),
                      np.linspace(float(raw.lon[0])+.05,float(raw.lon[-1])-.05,4),indexing="ij")
    row=np.arange(16)
    tbl=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),time=pd.Timestamp(point),station_id=[f"verified-site-{i}" for i in row],
        value=277.2+.2*row+.13*np.sin(row*.6),split="train",qc_flag="VALID",variable="air_temperature",unit="K"))
    tbl.attrs.update(source_id="verified separate current station air-temperature file",source_role="measured",crs="EPSG:4326",
                     time_basis="UTC",temporal_semantics="instantaneous")
    y,x=np.indices(pre[v].shape[1:])
    met=xr.Dataset(dict(wind=(("lat","lon"),3.1+.3*y+.11*x,
        dict(units="m s-1",physical_variable="wind_speed",temporal_semantics="instantaneous"))),
        coords=dict(lat=raw.lat,lon=raw.lon,time=pre.time.isel(time=0,drop=False)),
        attrs=dict(crs="EPSG:4326",source_id="verified independent original wind model",time_basis="UTC"))
    c=replace(c,observations=tbl,auxiliaries=(met,) if group=="joint" else (),
              parameters=dict(observation_crs="EPSG:4326",**({"feature_groups":{"weather":["wind"]}} if group=="joint" else {})))
    result=run(c,graph(a,s,b))
    report=backend_report(result,b[1])
    assert (report.get("actual_upstream_background_model") or report.get("model_feature_parent"))==a[1]
    z=result.data.dataset
    d=raw.copy(deep=True);d[v].values[1,1:3,1:3]+=5.7
    y=tbl.copy(deep=True);y.loc[4:8,"value"]+=.72
    assert float(abs(z[v]-run(replace(c,sources=(EcoDataBundle(d),)),graph(a,s,b)).data.dataset[v]).max())>.015
    assert float(abs(z[v]-run(replace(c,observations=y),graph(a,s,b)).data.dataset[v]).max())>.015
    with pytest.raises(ValueError):
        run(replace(c,observations=y.assign(time=y.time+pd.Timedelta(minutes=19))),graph(a,s,b))
    np.testing.assert_array_equal(z.time,point)
    netcdf(z,v)
