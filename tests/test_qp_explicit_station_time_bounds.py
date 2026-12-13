"""An exact QP station UTC label need not have the same measured time support."""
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
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

V,PHYS,U="pm25","mass_concentration_of_pm2p5_ambient_aerosol_in_air","ug m-3"
T=np.datetime64("2025-09-15T02:00:00","ns")+np.arange(6)*np.timedelta64(1,"h")
Y=30.1+.2*np.arange(4)
X=110.1+.2*np.arange(4)
Z=4.57+np.arange(len(T))[:,None,None]*.24+np.array([[.21,.81],[.59,1.28]])
QB=np.array([[T[0],T[3]],[T[3],T[-1]+np.timedelta64(1,"h")]])
QP="downscale.qp"
SEM="temporal.semantic_resample"


def fixture():
    m=xr.Dataset({V:(("time","lat","lon"),Z,dict(units=U,physical_variable=PHYS,data_kind="continuous",
            time_basis="UTC",temporal_semantics="interval_mean",spatial_semantics="cell_mean",
            physical_definition="true hourly areal mean of surface aerosol concentration")),
        "time_bounds":(("time","b"),np.column_stack((T,T+np.timedelta64(1,"h"))))},
        coords=dict(time=T,lat=(Y[::2]+Y[1::2])/2,lon=(X[::2]+X[1::2])/2),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-native-area-model"))
    m.time.attrs.update(time_basis="UTC",timezone="UTC",bounds="time_bounds")
    m.time.encoding["units"]=m.time_bounds.encoding["units"]="minutes since 2025-09-15"
    records=[]
    for j,(t,end) in enumerate(QB):
        for i,(y,x) in enumerate(zip(Y[[0,0,2,3]],X[[0,3,1,2]])):
            records.append(dict(time=f"{np.datetime_as_string(t,unit='s')}Z",
                interval_start=t,interval_end=end,station_id=f"independent-sensor-{i}",
                latitude=y,longitude=x,value=4.92+.31*j+.13*i,variable=PHYS,unit=U,
                split="train",qc_flag="VALID",source_role="measured"))
    o=pd.DataFrame(records)
    o.attrs.update(time_basis="UTC",source_role="measured",temporal_semantics="interval_mean")
    return AlgorithmContext((EcoDataBundle(m),),V,"continuous",tuple(Y),tuple(X),
        observations=o,model_constraints={"unit":U,"nonnegative":True})


def solve(c, *, last=True):
    steps=[dict(id="time",algorithm=SEM,parents=["source:0"],parameters={"target_time_frequency":"3h"})]
    if last:steps.append(dict(id="qp",algorithm=QP,parents=["time"],parameters={}))
    p=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=steps,output=steps[-1]["id"]),
                                              auto_bridge=False,allow_method_replanning=False)
    assert p.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return p.data.dataset


def test_real_qp_uses_aligned_declared_station_bounds_and_preserves_legacy():
    c=fixture()
    upstream=solve(c,last=False)
    actual=solve(c)
    np.testing.assert_array_equal(actual.time,T[[0,3]])
    np.testing.assert_array_equal(actual.time_bounds,QB)
    np.testing.assert_allclose(actual[V].values.reshape(2,2,2,2,2).mean(axis=(2,4)),
                               upstream[V],rtol=0,atol=1e-5)
    obs=c.observations
    unannotated=solve(replace(c,observations=obs.drop(columns=["interval_start","interval_end"])))
    np.testing.assert_array_equal(unannotated[V],actual[V])
    # ISO offsets make the time basis explicit without any DataFrame metadata.
    encoded=obs.copy(deep=True)
    encoded.attrs.clear()
    for col in ("interval_start","interval_end"):
        encoded[col]=pd.to_datetime(encoded[col],utc=True).dt.tz_convert("Asia/Shanghai").map(lambda t:t.isoformat())
    equivalent=solve(replace(c,observations=encoded))
    np.testing.assert_array_equal(equivalent[V],actual[V])
    (_,blob),_=artifact(actual,"same-dated-actual-interval-qp.nc",V)
    with xr.open_dataset(BytesIO(blob)) as read:
        np.testing.assert_array_equal(read[V],actual[V])
        np.testing.assert_array_equal(read.time_bounds,QB)
        assert read.time.attrs["bounds"]=="time_bounds"


@pytest.mark.parametrize("kind,pattern",[
    ("outside","interval endpoints differ"),("start_only","both interval_start and interval_end"),
    ("naive_unmarked","actual verified UTC datetimes"),("numeric","actual verified UTC datetimes"),
    ("invalid_nat","actual verified UTC datetimes"),("conflicting_clock","interval clock disagrees"),
])
def test_matching_labels_cannot_hide_incorrect_or_unverifiable_explicit_bounds(kind,pattern):
    c=fixture()
    o=c.observations.copy(deep=True)
    if kind=="outside":o.loc[1,"interval_end"]+=pd.Timedelta(minutes=13)
    elif kind=="start_only":o=o.drop(columns="interval_end")
    elif kind=="naive_unmarked":o.attrs.pop("time_basis")
    elif kind=="numeric":o["interval_end"]=np.arange(len(o))
    elif kind=="invalid_nat":o.loc[1,"interval_end"]=pd.NaT
    elif kind=="conflicting_clock":o.attrs["timezone"]="Asia/Shanghai"
    with pytest.raises(DAGError,match=pattern):
        solve(replace(c,observations=o))
