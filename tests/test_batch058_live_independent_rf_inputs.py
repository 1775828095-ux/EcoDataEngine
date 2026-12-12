"""Computed RF predictors come from live modeled work and genuinely independent measurements."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf, V
from test_batch049_live_station_forest_numeric_roles import measured


BG="fusion.station_rf_background"
JOINT="fusion.station_rf_joint"


def fixtures():
    c,d,a,w,_=rf()
    a=a.copy(deep=True)
    y,x=np.meshgrid(np.linspace(float(d.lat[0])-.023,float(d.lat[-1])+.027,5),
                    np.linspace(float(d.lon[0])-.041,float(d.lon[-1])+.038,5),indexing="ij")
    attrs=dict(a.attrs)
    a=pd.concat([a.iloc[:1].copy() for _ in range(y.size)],ignore_index=True)
    a.attrs.update(attrs)
    a.station_id=[f"first original net location {i}" for i in range(y.size)]
    a.latitude=y.ravel()
    a.longitude=x.ravel()
    a["value"]=8.8+.38*np.arange(len(a))+.41*np.cos(np.arange(len(a))*.41)
    w["wind"].attrs["physical_variable"]="wind_speed"
    w["temperature"].attrs["physical_variable"]="air_temperature"
    return replace(c,auxiliaries=(),parameters={"observation_crs":"EPSG:4326"}),d,a,measured(d),w


def points(d,a):
    columns=["latitude","longitude","station_id","variable","unit","qc_flag","split"]
    if "partition" in a:
        columns.append("partition")
    return xr.Dataset({
        V:("point",a.value.to_numpy(),{**d[V].attrs,"source_role":"measured","spatial_semantics":"point"}),
        **{col:("point",a[col].to_numpy() if col in {"latitude","longitude"} else a[col].astype(str).to_numpy())
           for col in columns}},coords={"point":np.arange(len(a)),"time":d.time},
        attrs={**a.attrs,"source_role":"measured"})


@pytest.mark.parametrize("first,second,options",[
    ("station.metpy_barnes",BG,{"search_radius":165000.,"minimum_neighbors":3}),
    ("station.pykrige_ordinary",BG,{"variogram_model":"linear"}),
    ("station.pykrige_ordinary",JOINT,{"variogram_model":"linear"}),
    ("station.metpy_linear",BG,{}),("station.metpy_linear",JOINT,{}),
    ("fusion.idw",JOINT,{"power":2.}),
    ("bridge.points_to_grid",BG,{"method":"linear"}),
    ("bridge.points_to_grid",JOINT,{"method":"idw"}),
])
def test_exact_same_utc_original_fit_flows_to_new_forest(first,second,options):
    c,d,a,b,w=fixtures()
    p=c.parameters.copy()
    role="rf_joint_independent_station_observations" if second==JOINT else "rf_background_independent_station_observations"
    if second==JOINT:
        p.update(rf_joint_independent_weather=w,feature_groups={"weather":list(w.data_vars)})

    def context(x,y):
        q=replace(c,observations=x,parameters={**p,role:y})
        if first=="bridge.points_to_grid":
            q=replace(q,observations=None,sources=(EcoDataBundle(points(d,x)),))
        return q

    g=graph(("actual_measured_A",first,["source:0"],options),("actual_new_forest_B",second,["actual_measured_A"],{}))
    out=run(context(a,b),g)
    receipt=backend_report(out,second)
    assert (receipt.get("actual_upstream_background_model") or receipt.get("model_feature_parent"))==first
    z=out.data.dataset
    aa=a.copy(deep=True)
    aa.loc[aa.index[5:16],"value"]+=2.6
    bb=b.copy(deep=True)
    bb.loc[bb.index[4:11],"value"]+=.98
    assert float(abs(run(context(aa,b),g).data.dataset[V]-z[V]).max())>.05
    assert float(abs(run(context(a,bb),g).data.dataset[V]-z[V]).max())>.05
    with pytest.raises(ValueError):
        run(context(a,b.assign(time=b.time+pd.Timedelta(minutes=17))),g)
    with pytest.raises(ValueError):
        run(context(a,b.assign(split="holdout")),g)
    with pytest.raises(ValueError,match="train-only"):
        run(context(a.assign(partition="holdout"),b),g)
    bb.loc[bb.index[0],"station_id"]=str(a.station_id.iloc[0]).upper()
    with pytest.raises(ValueError,match="disjoint"):
        run(context(a,bb),g)
    wrong=b.copy(deep=True)
    wrong.loc[wrong.index[0],["latitude","longitude"]]=a.iloc[12][["latitude","longitude"]].to_list()
    with pytest.raises(ValueError,match="disjoint"):
        run(context(a,wrong),g)
    with xr.open_dataset(BytesIO(artifact(z,"honest-live-distinct-station-fits.nc",V)[0][1])) as saved:
        np.testing.assert_array_equal(saved[V],z[V])
        np.testing.assert_array_equal(saved.time,d.time)
        assert saved[V].attrs["source_role"]=="model_estimate"
        assert saved[V].attrs["areal_support_status"]=="unverified_centre_estimate"


@pytest.mark.parametrize("target",[BG,JOINT])
def test_actual_bounded_interior_linear_recovery_supplies_predictor(target):
    from test_batch045_recovered_native_surface_edk import fixture,VAR

    c,d,_,_,_=fixture("linear")
    c=replace(c,parameters={},target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values))
    a=("real_bounded_linear","reconstruction.grid_gap_linear",["source:0"],
       {"grid_gap_recovery":True,"grid_gap_interior_only":True})
    aa=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(np.argwhere(aa.grid_gap_recovered.values),[[0,2,2]])
    x=aa.isel(time=0,drop=False).rename({VAR:V})
    yy,xx=np.indices(x[V].shape)
    w=xr.Dataset({"wind_speed":(("lat","lon"),2.+.12*yy+.17*xx,
                             {"physical_variable":"wind_speed","units":"m s-1","temporal_semantics":"instantaneous"}),
                  "relative_humidity":(("lat","lon"),70.+.38*yy+.15*xx*yy,
                             {"physical_variable":"relative_humidity","units":"%","temporal_semantics":"instantaneous"})},
                 coords={"lat":x.lat,"lon":x.lon,"time":x.time},
                 attrs={"crs":"EPSG:4326","time_basis":"UTC","source_id":"independent current test meteorology"})
    o=measured(x)
    o["value"]+=265.
    c=replace(c,observations=o,parameters={"observation_crs":"EPSG:4326"},
              auxiliaries=(w,) if target==JOINT else ())
    if target==JOINT:
        c=replace(c,parameters={**c.parameters,"feature_groups":{"weather":list(w.data_vars)}})
    b=("independent_actual_B",target,[a[0]],{})
    result=run(c,graph(a,b))
    z=result.data.dataset
    info=backend_report(result,target)
    assert (info.get("actual_upstream_background_model") or info.get("model_feature_parent"))==a[1]
    p=d.copy(deep=True);p[VAR].values[0,1:4,1:4]+=6.1
    assert float(abs(run(replace(c,sources=(EcoDataBundle(p),)),graph(a,b)).data.dataset[VAR]-z[VAR]).max())>.05
    h=o.copy(deep=True);h.loc[6:11,"value"]+=2.2
    assert float(abs(run(replace(c,observations=h),graph(a,b)).data.dataset[VAR]-z[VAR]).max())>.05
    p[VAR].values[0,0,0]=np.nan
    with pytest.raises(ValueError,match="Interior"):
        run(replace(c,sources=(EcoDataBundle(p),)),graph(a,b))
