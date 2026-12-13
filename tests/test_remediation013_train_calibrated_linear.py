"""Two separately fitted real operations, using earlier observations only in A."""
from dataclasses import replace
import os,json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_remediation008_station_routes import original
from test_remediation011_station_routes import V,instrument,interior
from test_remediation001_station_centre_handoffs import geometry

BASE=os.getenv("C013_BASE")=="1"
DYNAMIC="bias.dynamic_regime";SCALING="bias.xsdba_scaling";LINEAR="station.metpy_linear"
CASES={"12-050":DYNAMIC,"12-055":SCALING}


def inputs(k):
    plain=original(k)
    epoch=pd.Timestamp(plain.time.item()).floor("min")
    raw=plain.expand_dims(time=np.array([epoch.to_datetime64()])).copy(deep=True)
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    raw[V].attrs["physical_definition"]="instantaneous WGS84 surface air temperature"
    la,lo=np.meshgrid(raw.lat.values,raw.lon.values,indexing="ij")
    y=la-la.min();x=lo-lo.min()
    n=48+5*k
    old_time=pd.date_range(epoch-pd.Timedelta(days=365+365*k),periods=n,freq="D")
    old=raw.isel(time=np.zeros(n,dtype=int)).assign_coords(time=old_time).copy(deep=True)
    old.time.attrs.update(time_basis="UTC",timezone="UTC")
    step=np.arange(n)[:,None,None]
    old[V].values[:]=278.+3.7*y+2.2*x+.9*np.sin(.29*step)+.33*np.cos(.5*step+y)+.05*y*x
    old.attrs.update(split="train",ecodata_resource_role="historical_simulation",
         ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=V)
    obs=old.copy(deep=True)
    truth=279.+4.4*y+2.7*x+.44*np.sin(.31*step)+.13*np.cos(1.7*y+.4*step)+.29*np.sin(x*y*6.+k)
    obs[V].values[:]=truth
    obs[V].attrs.update(spatial_semantics="point",source_role="measured",ecodata_resource_provenance="measured")
    obs.attrs.update(source_id=f"earlier independent temperature centre surveys {k}",source_role="measured",
         ecodata_resource_provenance="measured",ecodata_resource_role="training_reference")
    obs["station_id"]=(("lat","lon"),np.array([f"earlier raw sensor {j}" for j in range(x.size)]).reshape(x.shape))
    mid=geometry(raw.lat.values,raw.lon.values,f"native temperature target coverage {k}")
    q=instrument(mid,epoch.to_datetime64(),k)
    q.attrs.update(source_id=f"distinct real current weather-station campaign {k}",
             source_role="measured",ecodata_resource_provenance="measured")
    g=interior(mid,epoch.to_datetime64(),k)
    g.attrs.update(source_id=f"actual independent output geometry {k}")
    return raw,old,obs,q,g

def ctx(raw,old,obs,q,g):
    return AlgorithmContext((EcoDataBundle(raw),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),
        parameters={RESULT_TARGET:g,RESOURCE:q,"prior_resources":{"historical_simulation":old,"training_reference":obs},
                    "target_grid":g,"observation_crs":"EPSG:4326"},model_constraints={"unit":"K"})

def edge(method):
    return graph(("A",method,["source:0"],{}),("B",LINEAR,["A"],{}))

@pytest.mark.parametrize("identifier",CASES)
@pytest.mark.parametrize("k",[0,1])
def test_live_calibrated_models_change_real_linear_residual(identifier,k):
    a,h,o,q,g=inputs(k);d=edge(CASES[identifier]);c=ctx(a,h,o,q,g)
    def station_only(input=q):
        return run(replace(c,sources=(EcoDataBundle(a.isel(time=0)),),observations=input,
                           parameters={"target_grid":g,"observation_crs":"EPSG:4326"}),
                   graph(("B",LINEAR,["source:0"],{}))).data.dataset
    compared=station_only()
    if BASE:
        with pytest.raises(ValueError,match="Actual parent contract|Earlier|training|actual live background") as ex:run(c,d)
        netcdf(compared,V)
        print(json.dumps(dict(phase="old",id=identifier,k=k,refusal=str(ex.value),NC=True)))
        return
    result=run(c,d);out=result.data.dataset
    p=backend_report(result,LINEAR);fit=backend_report(result,CASES[identifier])
    assert p["parent_numeric_values_used"] and p["verified_independent_measured_residual_parent"]==CASES[identifier]
    if identifier=="12-050":
        receipt=fit["verified_primary_dynamic"]
        assert fit["fit_scope"]=="earlier_development_only"
        assert not receipt["used_acceptance_labels_for_fitting"] and not receipt["used_application_values_for_fitting"]
        assert receipt["distinct_spatial_blocks"]>=9
    else:
        assert fit["training_application_overlap"]==0 and fit["test_used_for_fitting"] is False
        expected=(a[V]+o[V].mean("time")-h[V].mean("time")).isel(time=0).interp(lat=g.lat,lon=g.lon)
        np.testing.assert_allclose(out.metpy_live_background,expected,rtol=0,atol=1e-10)
    assert float(abs(out[V]-compared[V]).max())>.035
    np.testing.assert_allclose(out[V],out.metpy_live_background+out.metpy_measured_residual,rtol=0,atol=1e-10)
    current=a.copy(deep=True);current[V].values[:,2:5,2:5]+=2.08
    sensors=q.copy(deep=True);sensors.loc[2:10,"value"]+=.62
    fitting=o.copy(deep=True)
    if identifier=="12-050":
        fitting[V].values[:,:3,:4]+=.63;fitting[V].values[:,4:7,4:7]-=.47
    else:fitting[V].values[:,2:5,2:5]+=.81
    aa=run(ctx(current,h,o,q,g),d).data.dataset[V]-out[V]
    bb=run(ctx(a,h,o,sensors,g),d).data.dataset[V]-out[V]
    ff=run(ctx(a,h,fitting,q,g),d).data.dataset[V]-out[V]
    effects=[float(abs(t).max()) for t in (aa,bb,ff)]
    assert min(effects[:2])>.07 and effects[2]>(1e-4 if identifier=="12-050" else .01),effects
    for axis in ("lat","lon","time"):np.testing.assert_array_equal(out[axis],g[axis])
    netcdf(out,V)
    print(json.dumps(dict(phase="new",id=identifier,k=k,A=effects[0],B=effects[1],prior=effects[2],
               earlier=len(h.time),n_current_independent=len(q),NC=True)))

@pytest.mark.parametrize("method",CASES.values())
@pytest.mark.parametrize("error,reason",[("held","held"),("overlap","end before|before the original"),
      ("current_utc","actual variable, unit and UTC"),("reuse","independent.*identities|independently"),
      ("point_move","coordinates|support"),("unit","same-quantity.*K"),("model_truth","earlier measured")])
def test_measured_linear_has_no_shortcut_around_prior_and_current_data_guards(method,error,reason):
    a,h,o,q,g=inputs(0)
    if error=="held":o.attrs["split"]="holdout"
    if error=="overlap":
        diff=a.time.values[0]-h.time.values[-2]
        h,o=[b.assign_coords(time=b.time+diff) for b in (h,o)]
        for b in h,o:b.time.attrs["time_basis"]="UTC"
    if error=="current_utc":q.time+=pd.Timedelta(minutes=12)
    if error=="reuse":q.attrs["source_id"]=o.attrs["source_id"]
    if error=="point_move":o=o.assign_coords(lat=o.lat+.007)
    if error=="unit":o[V].attrs["units"]="degC"
    if error=="model_truth":o.attrs["source_role"]="model_estimate"
    with pytest.raises(ValueError,match=reason):run(ctx(a,h,o,q,g),edge(method))

@pytest.mark.parametrize("identifier",CASES)
def test_ordinary_desktop_uses_actual_earlier_roles_not_current_fit(tmp_path,identifier):
    from test_remediation009_train_desktop import scan_graph
    from ecodata.io.structures import table_dataset
    from test_remediation010_train_desktop import check_result

    d,o,r,q,g=inputs(1)
    r.attrs["ecodata_resource_provenance"]="measured"
    o.attrs["ecodata_resource_provenance"]="simulation"
    xyz=g.drop_vars("time").assign(geometry=(("lat","lon"),np.zeros((len(g.lat),len(g.lon))),dict(units="1")))
    bundle=dict(ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=V)
    xyz.attrs.update(**bundle,ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry")
    qtab=table_dataset(q,crs="EPSG:4326").assign_attrs({**q.attrs,**bundle,"ecodata_resource_role":"observations"})
    files={"current.nc":(d,V),"geometry.nc":(xyz,"geometry"),"current-stations.nc":(qtab,"value"),
           "earlier-model.nc":(o,V),"earlier-measured.nc":(r,V)}
    scan,row=scan_graph(tmp_path,files,edge(CASES[identifier])["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations","historical_simulation","training_reference"}
    actual=run(ctx(d,o,r,q,g),edge(CASES[identifier])).data.dataset
    check_result(scan,row,V,actual,identifier)
