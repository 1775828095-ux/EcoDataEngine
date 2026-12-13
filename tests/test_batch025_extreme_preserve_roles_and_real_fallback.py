"""Batch 025 true, declared, native station daily rain; all records synthetic."""
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

E="bias.xsdba_extreme"
F="fusion.series_missing_fallback"
W="fusion.primary_weighted_mean"
P="constraint.declared_range_projection"
V="precipitation"
SID="river-east-independent-model"
GAUGE="river-east-earlier-recorded-gauge"
PEER="separate-hydrology-estimate"
SITE="surveyed-site-RE-11"
SPAN=1460
SIZ=390
REG=platform_registry()
PIPE=UnifiedAlgorithmPipeline(REG)

def station(values,start,identity,*,role="model_estimate",split="application"):
    times=pd.date_range(start,periods=len(values),freq="D").to_numpy(dtype="datetime64[ns]")
    attrs=dict(units="mm",physical_variable="precipitation_amount",
        physical_definition="rainwater accumulation at surveyed site over exact UTC day",
        spatial_semantics="point",temporal_semantics="interval_total",time_basis="UTC",
        source_role=role,data_kind="continuous")
    ds=xr.Dataset({V:(("time",),np.array(values,dtype=float),attrs),
         "time_bounds":(("time","bnds"),np.column_stack([times,times+np.timedelta64(1,"D")]))},
         coords=dict(time=times,lat=30.37,lon=110.18),
         attrs=dict(crs="EPSG:4326",entity_id=SITE,station_id=SITE,source_id=identity,
                    time_basis="UTC",source_role=role,split=split))
    ds.lat.attrs.update(units="degrees_north",standard_name="latitude")
    ds.lon.attrs.update(units="degrees_east",standard_name="longitude")
    ds.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    ds.time.encoding["calendar"]=ds.time_bounds.encoding["calendar"]="proleptic_gregorian"
    return ds

def data():
    def rain(n,rng):
        values=rng.gamma(3.,.95,n)
        for t in range(7,n-3,7):
            values[t:t+3]+=np.array([.2,1.,.3])*rng.weibull(1.7)*15.
        return values
    historical_weather=rain(SPAN,np.random.default_rng(2026121101))
    hist_v=.17+.97*historical_weather+np.random.default_rng(2026121105).uniform(-.03,.31,SPAN)
    ref_v=.47+1.04*historical_weather**1.008+np.random.default_rng(2026121102).uniform(-.23,.23,SPAN)
    application_weather=rain(SIZ,np.random.default_rng(2026121103))
    app_v=.17+.97*application_weather+np.random.default_rng(2026121106).uniform(-.03,.31,SIZ)
    peer_v=.4+.87*application_weather+np.random.default_rng(2026121104).uniform(.04,.76,SIZ)
    app=station(app_v,"2025-01-01",SID)
    prior=station(hist_v,"2021-01-01",SID,split="train")
    obs=station(ref_v,"2021-01-01",GAUGE,role="measured",split="train")
    peer=station(peer_v,"2025-01-01",PEER)
    return app,prior,obs,peer

def arrays(ds):
    return ds[V].assign_attrs({**ds[V].attrs,**ds.attrs})

def node(name,algorithm,parents,**parameters):
    return dict(id=name,algorithm=algorithm,parents=parents,parameters=parameters)

def execute(nodes,sources,prior,obs,*,bound=True,extra=None):
    context=AlgorithmContext(tuple(EcoDataBundle(d) for d in sources),V,"continuous",
        model_constraints=dict(nonnegative=True,unit="mm"),
        parameters=dict(training_reference=arrays(obs),historical_simulation=arrays(prior),
                  cluster_thresh="4 mm",q_thresh=.80,frac=.30,power=1,nquantiles=10,
                  **({"calibration_source_id":SID} if bound else {}),**(extra or {})))
    r=PIPE.run_graph(context,dict(nodes=nodes,output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    return r.data.dataset,r

def perturb(ds,k,amount):
    result=ds.copy(deep=True)
    result[V].values[k]+=amount
    return result

def verify_seal(ds,full):
    file,_=artifact(ds,"batch025-actual-rain-precipitation.nc",V)
    with xr.open_dataset(BytesIO(file[1])) as read:
        np.testing.assert_allclose(read[V],ds[V],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(read.time_bounds,full.time_bounds)
        assert read.time.attrs.get("bounds")=="time_bounds"
        assert read[V].attrs["units"]=="mm" and read[V].attrs["temporal_semantics"]=="interval_total"
        assert read[V].attrs["spatial_semantics"]=="point" and np.isfinite(read[V]).all()
        assert float(read.lat)==float(full.lat) and float(read.lon)==float(full.lon)
        return sha256(read[V].values.tobytes()).hexdigest()


import pytest

@pytest.fixture(scope="module")
def sources():
    if REG.get(E).spec.status != "available":
        pytest.skip("Actual external xsdba installation is required")
    return data()

def test_native_extreme_numeric_declared_weight_and_retains_application_role(sources):
    app,prior,obs,peer=sources
    # Explicit prior source/split attrs are dangerous here: xsdba 0.5 took
    # them from the earlier reference instead of the real output source.
    app=app.copy(deep=True)
    app[V].attrs.update(source_id=SID,split="application",long_name="daily estimated rainfall")
    e=node("tail",E,["source:0"])
    w=node("weighted",W,["tail","source:1"],primary_index=0,primary_share=.72)
    base,r=execute([e],[app],prior,obs)
    assert base[V].attrs["source_id"]==SID
    assert base[V].attrs["split"]=="application"
    assert base[V].attrs["long_name"]=="daily estimated rainfall"
    assert base[V].attrs["source_role"]=="model_estimate"
    assert base.attrs["bias_adjustment_applied"]==E
    assert float(abs(base[V]-app[V]).max())>2.
    result,_=execute([e,w],[app,peer],prior,obs)
    np.testing.assert_allclose(result[V],.72*base[V]+.28*peer[V],rtol=0,atol=5e-13)
    peak=int(np.argmax(app[V].values))
    a,_=execute([e,w],[perturb(app,peak,.9),peer],prior,obs)
    b,_=execute([e,w],[app,perturb(peer,peak,1.6)],prior,obs)
    assert float(abs(a[V]-result[V]).max())>.6
    np.testing.assert_allclose(b[V]-result[V],np.eye(SIZ)[peak]*.28*1.6,rtol=0,atol=5e-13)
    verify_seal(result,app)

def test_native_extreme_numeric_donor_only_for_three_actual_primary_outages(sources):
    app,prior,obs,peer=sources
    peak=int(np.argmax(app[V].values))
    holes=np.array([5,peak,178])
    peer=peer.copy(deep=True)
    peer[V].values[holes]=np.nan
    e=node("tail",E,["source:0"])
    f=node("fallback",F,["tail","source:1"],primary_index=1)
    base,_=execute([e],[app],prior,obs)
    out,_=execute([e,f],[app,peer],prior,obs)
    mask=np.isin(np.arange(SIZ),holes)
    np.testing.assert_allclose(out[V],np.where(mask,base[V],peer[V]),rtol=0,atol=1e-12)
    moved,_=execute([e,f],[perturb(app,peak,.9),peer],prior,obs)
    assert abs(float((moved[V]-out[V]).isel(time=peak)))>.9
    np.testing.assert_array_equal(moved[V].values[~mask],out[V].values[~mask])
    verify_seal(out,app)

@pytest.mark.parametrize("condition", ["mixed", "future", "cadence"])
def test_extreme_rejects_unverified_training_fit(sources,condition):
    app,prior,obs,peer=sources
    e=node("tail",E,["source:0"])
    nodes=[e];ds=[app]
    if condition=="mixed":
        app=app.copy(deep=True)
        app[V].values[[5,134,178]]=np.nan
        nodes=[node("fallback",F,["source:0","source:1"],primary_index=0),dict(e,parents=["fallback"])]
        ds=[app,peer]
        match="both contributing fallback sources"
    elif condition=="future":
        prior=station(prior[V],"2031-01-01",SID,split="train")
        obs=station(obs[V],"2031-01-01",GAUGE,role="measured",split="train")
        match="strictly before"
    else:
        prior=prior.isel(time=slice(None,None,2))
        obs=obs.isel(time=slice(None,None,2))
        match="same sampling cadence"
    with pytest.raises(ValueError,match=match):
        execute(nodes,ds,prior,obs)
