"""Independent earlier centre error, never the original instruments' uncertainty."""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation005_measured_natural_routes import scene, NAT, STATION_MID
from test_remediation006_station_checks import record, VAR,geometry

B="fusion.uncertainty_weighted"
SIDE="workflow_uncertainty_candidates"


def scenario(v=0,old=False):
    ctx,raw,obs,_,_,g,A=scene(v)
    ctx=replace(ctx,parameters={**ctx.parameters,STATION_MID:g.drop_vars("time")})
    plugin=platform_registry().get(NAT)
    app=plugin.run(ctx).data
    target=app.dataset[VAR]
    y,x=np.indices(target.shape)
    fattrs={**target.attrs,"time_basis":"UTC","source_role":"model_estimate"}
    peer=xr.Dataset({VAR:(("lat","lon"),283.37+.42*y+.76*x+.035*y*x+v*.28,fattrs),
              "uncertainty":(("lat","lon"),.75+.022*y+.034*x,dict(units="K",uncertainty_kind="standard_deviation"))},
              coords=target.coords,attrs=dict(source_id="independent original atmospheric peer "+str(v),
                          source_role="model_estimate",time_basis="UTC",crs="EPSG:4326"))
    samples=[]
    differences=[]
    for m in range(9):
        when=raw.time.values-np.timedelta64(18-m*2,"D")
        before=raw.assign_coords(time=when);before.time.attrs["time_basis"]="UTC"
        train=obs.copy(deep=True);train.time=pd.Timestamp(when);j=np.arange(len(train))
        train.value+=.19*m+.12*np.sin(j*.58+.65*m)
        g_before=geometry(g.lat.values,g.lon.values,g.attrs["source_id"],when)
        c2=replace(ctx,sources=(EcoDataBundle(before),),observations=train,
                  parameters={**ctx.parameters,"target_grid":g_before,STATION_MID:g_before.drop_vars("time")})
        previous=plugin.run(c2).data
        observed=283.1+.69*y+.42*x+.17*x*y+.106*np.sin(.43*x+.53*y+.67*m)+.13*m+v*.07
        sites=np.array([f"independent-test-centre-{i}" for i in range(y.size)]).reshape(y.shape)
        field=xr.Dataset({VAR:(("lat","lon"),observed,{**fattrs,"spatial_semantics":"point","source_role":"measured"}),
                          "station_id":(("lat","lon"),sites)},
                  coords=previous.dataset[VAR].coords,attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured",
                      source_id=f"independent original calibration instrument network {v}",split="development"))
        samples.append((previous,field));differences.append((previous.dataset[VAR].values-observed)**2)
    measured_sigma=np.sqrt(np.mean(differences,axis=0))
    archive=f"independent historical matched output total error {v}"
    if old:
        sigma=target.coords.to_dataset()
        sigma["uncertainty"]=(("lat","lon"),measured_sigma,{**fattrs,"uncertainty_kind":"standard_deviation"})
        sigma.attrs.update(source_id=archive,crs="EPSG:4326",time_basis="UTC",
                ecodata_resource_role="output_uncertainty",ecodata_resource_provenance="independent_calibration",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,uncertainty_for_algorithm=NAT,
                calibration_end=str(samples[-1][0].dataset.time.values))
    else:
        from ecodata.algorithms.metpy_centre_total_error import calibrate

        sigma=calibrate(app,samples,VAR,archive)
        np.testing.assert_allclose(sigma.uncertainty,measured_sigma,atol=1e-13,rtol=0)
        # The separately supplied earlier calibration file is actually serializable and reloaded.
        payload=sigma.to_netcdf(engine="h5netcdf")
        with xr.open_dataset(BytesIO(payload)) as file:sigma=file.load()
    c=replace(ctx,sources=(EcoDataBundle(raw),EcoDataBundle(peer)),parameters={**ctx.parameters,SIDE:(sigma,)})
    return c,raw,obs,app,peer,sigma,samples,A,("B",B,["A","source:1"],{})


@pytest.mark.parametrize("v",[0,1])
def test_natural_weighted_exact_live_total_errors_and_old_equivalent(v):
    old=bool(os.getenv("BASELINE006"))
    c,d,q,app,peer,s,samples,A,Bn=scenario(v,old=old)
    f=run(c,graph(A,Bn));z=f.data.dataset
    receipt=backend_report(f,B)["uncertainty_bindings"][0]
    assert receipt["provenance"]=="independent_calibration"
    if not old:assert receipt["uncertainty_recipe_fingerprint"]==s.attrs["uncertainty_recipe_fingerprint"]
    w1,w2=1/s.uncertainty.values**2,1/peer.uncertainty.values**2
    expected=(w1*app.dataset[VAR].values+w2*peer[VAR].values)/(w1+w2)
    np.testing.assert_allclose(z[VAR],expected,rtol=0,atol=1e-12)
    assert z.time.values==d.time.values
    n=q.copy(deep=True);n.loc[6:14,"value"]+=1.68
    p=peer.copy(deep=True);p[VAR].values[1:3,1:3]+=1.31
    a=run(replace(c,observations=n),graph(A,Bn)).data.dataset
    b=run(replace(c,sources=(c.sources[0],EcoDataBundle(p))),graph(A,Bn)).data.dataset
    da=float(abs(z[VAR]-a[VAR]).max());db=float(abs(z[VAR]-b[VAR]).max())
    assert min(da,db)>.20
    carrier=d.copy(deep=True);carrier[VAR].values[:]+=7.3
    inert=run(replace(c,sources=(EcoDataBundle(carrier),c.sources[1])),graph(A,Bn)).data.dataset
    np.testing.assert_array_equal(inert[VAR],z[VAR])
    netcdf(z,VAR)
    record("STATION50V6",rid="06-088",case=v,A_only=da,B_only=db,earlier_dates=len(samples),NC=True,
       geometry_carrier_inert=True,oracle=float(abs(z[VAR].values-expected).max()),utc=str(z.time.values),previous=old)


@pytest.fixture(scope="module")
def full():
    return scenario(0)


@pytest.mark.parametrize("fault,match",[("sensor sigma","separately calibrated total error"),
  ("wrong recipe","does not match the actual recipe fingerprint"),("reused sensor","sites disjoint"),
  ("different time","matching coordinate labels"),("different geometry","matching coordinate labels"),
  ("same peer","not the original fitter"),("detached","detached archive"),("held peer","protected data"),
  ("future","precede the original application"),("matched clock held rows","must actually fit")])
def test_weighted_metpy_refuses_calibration_substitutes(full,fault,match):
    c,d,o,p,z,s,h,A,N=deepcopy(full)
    if fault=="sensor sigma":s.attrs.update(ecodata_resource_provenance="propagated",uncertainty_method="raw sensor sigma")
    if fault=="wrong recipe":s.attrs["uncertainty_recipe_fingerprint"]="1"*64
    if fault=="reused sensor":s.attrs["calibration_reference_source_id"]=o.attrs["source_id"].upper()
    if fault=="different time":s=s.assign_coords(time=s.time.values+np.timedelta64(15,"m"))
    if fault=="different geometry":s=s.assign_coords(lat=s.lat.values+.003)
    if fault=="same peer":z.attrs["source_id"]=o.attrs["source_id"]
    if fault=="held peer":z.attrs["dataset_split"]="acceptance"
    if fault=="future":s.attrs["calibration_end"]=str(d.time.values+np.timedelta64(2,"h"))
    if fault=="matched clock held rows":o["dataset_split"]=["acceptance"]+["train"]*(len(o)-1)
    g=graph(A,N)
    if fault=="detached":
        from ecodata.desktop.pair_processing import artifact
        (_,payload),_=artifact(p.dataset,"metpy-centres-without-live-receipt.nc",VAR)
        with xr.open_dataset(BytesIO(payload)) as saved:d=saved.load()
        g=graph(("B",B,["source:0","source:1"],{}))
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(z)),observations=o,parameters={**c.parameters,SIDE:(s,)})
    with pytest.raises(ValueError,match=match):run(c,g)


@pytest.mark.parametrize("bad",["old sensor ID","old sensor source","held reference","different unit"])
def test_calibrator_refuses_nonindependent_earlier_measurements(full,bad):
    from ecodata.algorithms.metpy_centre_total_error import calibrate

    c,d,o,p,z,s,h,A,N=deepcopy(full)
    previous,r=h[1]
    if bad=="old sensor ID":r.station_id.values[0,0]=o.station_id.iloc[1]
    if bad=="old sensor source":r.attrs["source_id"]=o.attrs["source_id"].upper()
    if bad=="held reference":r["dataset_split"]=xr.DataArray("acceptance")
    if bad=="different unit":r[VAR].attrs["units"]="degC"
    h[1]=(previous,r)
    with pytest.raises(SchemaError,match="distinct earlier native centre measurements"):
        calibrate(p,h,VAR,s.attrs["source_id"])
