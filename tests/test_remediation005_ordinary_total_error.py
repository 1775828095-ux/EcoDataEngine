"""Ordinary point proxies and prior independent exact-recipe output RMS error."""
from dataclasses import replace
from copy import deepcopy
import json
import os
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,shape

A="raster_task.station.pykrige_ordinary"
B="fusion.uncertainty_weighted"
UP=("A",A,["source:0"],{})
FUSE=("B",B,["A","source:1"],{})
CASE="workflow_uncertainty_candidates"


def setup(var, *, old=False):
    raw,_,target=shape("spatial.regrid.nearest",var)
    d=raw.copy(deep=True);y,x=np.indices(raw[VAR].shape)
    d[VAR].values[:]+=.12*np.sin(.41*y+.83*x+var*.18)
    d[VAR].attrs["physical_definition"]="instantaneous temperature at matched native model and observing locations"
    ctx=AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",tuple(target.lat.values),tuple(target.lon.values),
                         model_constraints={"unit":"K"},parameters={"target_grid":target})
    from ecodata.algorithms.platform_search import platform_registry
    ordinary=platform_registry().get(A)
    execute=(lambda c: run(c,graph(UP)).data) if old else (lambda c: ordinary.run(c).data)
    actual=execute(ctx)
    coords=actual.dataset[VAR].coords
    yy,xx=np.indices(actual.dataset[VAR].shape)
    rootmeta={**actual.dataset[VAR].attrs,"source_role":"model_estimate","spatial_semantics":"grid_estimate","time_basis":"UTC"}
    peer=xr.Dataset(
        {VAR:(("lat","lon"),285.1+.21*yy+.61*xx+.08*yy*xx+var*.31,rootmeta),
         "uncertainty":(("lat","lon"),.72+.031*yy+.022*xx,{"units":"K","uncertainty_kind":"standard_deviation"})},
         coords=coords,attrs=dict(source_id=f"independent origin model peer {var}",source_role="model_estimate",
                                 crs="EPSG:4326",time_basis="UTC"))
    rows=[]
    errors=[]
    for i in range(9):
        t=d.time.values-np.timedelta64(22-2*i,"D")
        p=d.assign_coords(time=t);p.time.attrs["time_basis"]="UTC"
        p[VAR]=p[VAR].copy(deep=True);p[VAR].values[:]+=.23*i+.19*np.sin(y*.53+x*.27+i)
        g=geometry(target.lat.values,target.lon.values,target.attrs["source_id"],t)
        v=execute(replace(ctx,sources=(EcoDataBundle(p),),parameters={"target_grid":g}))
        # Independent synthetic reference has its own process and no dependence on Kriging.
        values=286.1+.188*i+var*.49+.46*yy+.32*xx+.2*np.cos(.7*i+.35*xx+.64*yy)
        native=xr.Dataset({VAR:(("lat","lon"),values,{**rootmeta,"spatial_semantics":"point","source_role":"measured"})},
                  coords=g.coords,attrs=dict(source_id=f"independent physical calibration measuring instruments {var}",
                                source_role="measured",time_basis="UTC",crs="EPSG:4326",split="development"))
        rows.append((v,native))
        errors.append((v.dataset[VAR].values-values)**2)
    sigma=np.sqrt(np.mean(errors,axis=0))
    if old:
        # Equivalent legitimately independently computed sigma using old registered exact runs.
        side=actual.dataset[VAR].coords.to_dataset()
        side["uncertainty"]=(("lat","lon"),sigma,{**rootmeta,"uncertainty_kind":"standard_deviation"})
        side.attrs.update(crs="EPSG:4326",time_basis="UTC",source_id=f"original independent error archive {var}",
             ecodata_resource_role="output_uncertainty",ecodata_resource_provenance="independent_calibration",
             ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,uncertainty_for_algorithm=A,
             calibration_end=str(rows[-1][0].dataset.time.values))
    else:
        from ecodata.algorithms.raster_ordinary_total_error import calibrate
        side=calibrate(actual,rows,VAR,f"original independent error archive {var}")
        np.testing.assert_allclose(side.uncertainty,sigma,atol=1e-13,rtol=0)
    context=replace(ctx,sources=(*ctx.sources,EcoDataBundle(peer)),parameters={**ctx.parameters,CASE:(side,)})
    return context,d,peer,actual,side,rows


def weighted(var,old=False):
    c,d,p,exact,s,rows=setup(var,old=old)
    both=run(c,graph(UP,FUSE))
    out=both.data.dataset
    br=backend_report(both,B)
    first,second=br["uncertainty_bindings"]
    assert first["provenance"]=="independent_calibration" and second["provenance"]=="native_source_sigma"
    if not old:assert first["uncertainty_recipe_fingerprint"]==s.attrs["uncertainty_recipe_fingerprint"]
    w1,w2=1/s.uncertainty.values**2,1/p.uncertainty.values**2
    oracle=(w1*exact.dataset[VAR].values+w2*p[VAR].values)/(w1+w2)
    np.testing.assert_allclose(out[VAR].values,oracle,atol=1e-11,rtol=0)
    assert out.time.values==d.time.values and "kriging_variance" not in out
    d2=d.copy(deep=True);d2[VAR].values[2:6,2:6]+=1.21
    p2=p.copy(deep=True);p2[VAR].values[1:3,2:4]+=.88
    bb=run(replace(c,sources=(EcoDataBundle(d2),c.sources[1])),graph(UP,FUSE)).data.dataset
    cc=run(replace(c,sources=(c.sources[0],EcoDataBundle(p2))),graph(UP,FUSE)).data.dataset
    da=float(abs(out[VAR]-bb[VAR]).max());db=float(abs(out[VAR]-cc[VAR]).max())
    assert min(da,db)>.18
    netcdf(out,VAR)
    print("STATION50V5 "+json.dumps(dict(rid="05-023",case=var,A_only=da,B_only=db,verified_UTC=str(out.time.values),
            NC=True,old_exact_calibrated=old,earlier_days=len(rows),oracle=float(abs(out[VAR].values-oracle).max()))))


@pytest.mark.parametrize("var",[0,1])
def test_verified_prior_total_error_and_numeric_sources(var):
    weighted(var)


@pytest.mark.parametrize("var",[0,1])
def test_exact_old_calibrated_sidecar_or_current_requires_recipe_fingerprint(var):
    if os.getenv("BASELINE005")=="1":
        weighted(var,old=True)
        return
    c,_,_,_,prior_sigma,_=setup(var)
    unbound=prior_sigma.copy(deep=True)
    unbound.attrs.pop("uncertainty_recipe_fingerprint")
    with pytest.raises(ValueError,match="requires a recipe fingerprint"):
        run(replace(c,parameters={**c.parameters,CASE:(unbound,)}),graph(UP,FUSE))


@pytest.fixture(scope="module")
def fixed_calibration():
    return setup(0)


@pytest.mark.parametrize("fault,match",[
    ("conditional","Conditional Kriging variance"),("wrong-recipe","actual recipe fingerprint"),
    ("missing-recipe","requires a recipe fingerprint"),("later","precede the original application"),
    ("wrong-clock","exactly matching coordinate labels"),("wrong-support","disagree on spatial_semantics"),
    ("shared-reference","distinct measured calibration archive"),("no-archive","Missing evidenced output uncertainty"),
    ("bad-provenance","separately calibrated total error"),("detached","not a detached output"),
    ("held-sigma","distinct measured calibration archive"),("held-peer","not held or fitted data"),
    ("wrong-variogram","actual recipe fingerprint"),
])
def test_forbidden_surrogate_or_incompatible_uncertainty(fault,match,fixed_calibration):
    c,d,p,actual,s,rows=deepcopy(fixed_calibration)
    s=s.copy(deep=True)
    extra={};root=UP;dag=None
    if fault=="conditional":extra["uncertainty_variable"]="kriging_variance"
    if fault=="wrong-recipe":s.attrs["uncertainty_recipe_fingerprint"]="f"*64
    if fault=="missing-recipe":s.attrs.pop("uncertainty_recipe_fingerprint")
    if fault=="later":s.attrs["calibration_end"]=str(d.time.values+np.timedelta64(1,"m"))
    if fault=="wrong-clock":s=s.assign_coords(time=s.time.values+np.timedelta64(14,"m"))
    if fault=="wrong-support":s.uncertainty.attrs["spatial_semantics"]="cell_mean"
    if fault=="shared-reference":s.attrs["calibration_reference_source_id"]=p.attrs["source_id"].upper()
    if fault=="bad-provenance":s.attrs.update(ecodata_resource_provenance="propagated",uncertainty_method="conditional variance")
    if fault=="held-sigma":s["partition"]=xr.DataArray("acceptance")
    if fault=="held-peer":p["partition"]=xr.DataArray("acceptance")
    if fault=="wrong-variogram":extra["variogram_model"]="gaussian"
    if fault=="detached":
        c=replace(c,sources=(EcoDataBundle(actual.dataset),c.sources[1]))
        dag=graph(("B",B,["source:0","source:1"],{}))
    if dag is None:dag=graph(root,FUSE)
    params={**c.parameters,CASE:() if fault=="no-archive" else (s,),**extra}
    with pytest.raises(ValueError,match=match):
        run(replace(c,parameters=params),dag)


@pytest.mark.parametrize("fault,match",[("short","eight distinct earlier UTC days"),("late","earlier native centre measurements"),
  ("held","earlier native centre measurements"),("imputed","earlier native centre measurements"),
  ("incoherent unit","earlier native centre measurements"),("mismatched site coordinate","earlier native centre measurements")])
def test_earlier_calibration_validation(fault,match,fixed_calibration):
    from ecodata.algorithms.raster_ordinary_total_error import calibrate

    c,d,p,actual,s,rows=deepcopy(fixed_calibration)
    simulated,obs=rows[0]
    if fault=="short":rows=rows[:7]
    else:
        if fault=="late":simulated=actual;obs=obs.assign_coords(time=d.time)
        if fault=="held":obs=obs.assign_attrs(split="holdout")
        if fault=="imputed":obs=obs.assign_attrs(source_role="model_estimate")
        if fault=="incoherent unit":obs[VAR].attrs["units"]="degC"
        if fault=="mismatched site coordinate":obs=obs.assign_coords(lon=obs.lon+.005)
        rows[0]=(simulated,obs)
    with pytest.raises(SchemaError,match=match):
        calibrate(actual,rows,VAR,s.attrs["source_id"])
