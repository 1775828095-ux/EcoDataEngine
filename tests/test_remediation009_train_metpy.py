"""Complete original fixed-hour measurement cohorts, not synthetic graph-only matches."""
from dataclasses import replace
from io import BytesIO
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
BARNES="station.metpy_barnes"; CRESSMAN="station.metpy_cressman"; LINEAR="station.metpy_linear"
QDM="bias.xsdba_qdm"; RASTER="raster_task.nonnegative"; SERIES="constraint.series_nonnegative"
STATS="temporal.xclim_statistics"; EARLIER="historical_station_observations"

REG=platform_registry()
V="weather_field"
G_Y=(34.19,34.35,34.62); G_X=(109.19,109.41,109.64)
YS=np.array([34.,34.,35.,35.,34.18,34.54,34.78,34.41])
XS=np.array([109.,110.,109.,110.,109.57,109.21,109.61,109.77])

def op(key,method,parent="source:0",**params):
    return dict(id=key,algorithm=method,parents=[parent],parameters=params)


def execute(c,*nodes):
    return execute_field_graph(dict(nodes=list(nodes),output=nodes[-1]["id"]),REG,c,auto_bridge=False)


def graph(a,b,**p):
    return [op("A",a),op("B",b,"A",**p)]


def input_data(alt,*,pm=False,single=False,earlier=False,n=None):
    days=n or ((75 if alt else 68) if earlier else (28 if alt else 24))
    epoch=("2018-08-22" if alt else "2019-08-16") if earlier else ("2022-08-28" if alt else "2024-08-03")
    phase=8 if alt else 14
    t=pd.date_range(epoch,periods=days)+pd.Timedelta(hours=phase)
    ys=(33.9,34.18,34.42,34.72,35.04); xs=(108.9,109.17,109.46,109.73,110.04)
    unit="ug/m3" if pm else "K"
    physical="particulate_matter_2p5" if pm else "air_temperature"
    g=xr.Dataset(coords=dict(lat=list(G_Y),lon=list(G_X)),attrs=dict(source_id="surveyed centre geometry",crs="EPSG:4326"))
    ds=xr.Dataset({V:(("time","lat","lon"),np.broadcast_to(np.linspace(0,1,len(t))[:,None,None]+(4. if pm else 280.),(len(t),5,5)).copy(),
                       dict(units=unit,physical_variable=physical,temporal_semantics="instantaneous",
                            spatial_semantics="grid_estimate",time_basis="UTC",data_kind="continuous"))},
               coords=dict(time=t.to_numpy(dtype="datetime64[ns]"),lat=list(ys),lon=list(xs)),
               attrs=dict(crs="EPSG:4326",source_id="primary weather geometry file",source_role="forecast",time_basis="UTC"))
    ds.time.attrs.update(timezone="UTC",time_basis="UTC")
    j=np.arange(len(t),dtype=float)
    v=(6. if pm else 284.)+.032*j[:,None]+1.4*np.sin(j[:,None]*.277+.18*alt)+.72*(YS-34.)[None]+.38*(XS-109.)[None]**2+.14*np.cos(j[:,None]*.55+np.arange(len(YS))[None])
    if single:
        t=t[4:5];v=v[4:5];ds=ds.isel(time=4)
    q=pd.DataFrame(dict(time=np.repeat(t.values,len(YS)),station_id=np.tile([f"independent-{x}" for x in range(len(YS))],len(t)),
                        latitude=np.tile(YS,len(t)),longitude=np.tile(XS,len(t)),value=v.ravel(),qc_flag="VALID",
                        unit=unit,variable=physical,split="train"))
    q.attrs.update(crs="EPSG:4326",source_id="older actual stations" if earlier else "current actual stations",
                    source_role="measured",ecodata_resource_provenance="measured",time_basis="UTC",temporal_semantics="instantaneous")
    return ds,q,g


def ctx(ds,q,g,**params):
    return AlgorithmContext((EcoDataBundle(ds),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),
        observations=q,parameters={"target_grid":g,"observation_crs":"EPSG:4326",**params},
        model_constraints={"unit":ds[V].attrs["units"],"output_unit":ds[V].attrs["units"]})


def reopen(d):
    file,_=artifact(d,"cycle009-daily-station.nc",V)
    with xr.open_dataset(BytesIO(file[1])) as nc:
        np.testing.assert_allclose(nc[V],d[V],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(nc.time,d.time)
        for k in ("time_bounds","daily_state_sample_utc"):
            if k in d:np.testing.assert_array_equal(nc[k],d[k])


def rerun_each(c,operator):
    data=c.sources[0].dataset
    g=c.parameters["target_grid"]
    frame=c.observations
    values=[]
    for i,date in enumerate(data.time.values):
        x=frame.loc[frame.time==date].copy()
        p=REG.get(operator).run(ctx(data.isel(time=i),x,g))
        np.testing.assert_array_equal(p.data.dataset.time,date)
        values.append(p.data.dataset[V].values)
    return xr.DataArray(np.stack(values),dims=("time","lat","lon"),coords=dict(time=data.time,lat=g.lat,lon=g.lon))


@pytest.mark.parametrize("alt",[0,1])
def test_repeated_barnes_and_actual_xclim_verified_new_statistics(alt):
    ds,q,g=input_data(alt);c=ctx(ds,q,g)
    width=7 if alt else 6
    n=graph(BARNES,STATS,statistic="mean",target_frequency=f"{width}D",temporal_semantics="state")
    out,trace=execute(c,*n)
    stage=rerun_each(c,BARNES)
    oracle=stage.values.reshape(4,width,3,3).mean(1)
    np.testing.assert_allclose(oracle,out[V],atol=1e-10)
    np.testing.assert_array_equal(out.daily_state_sample_utc,ds.time)
    assert (out.contributing_sample_count==width).all()
    assert out[V].attrs["temporal_semantics"]=="period_statistic" and "not continuous" in out[V].attrs["physical_definition"]
    mod=q.copy();mod.loc[mod.time==ds.time.values[3],"value"] += 1.75
    changed,_=execute(ctx(ds,mod,g),*n)
    effects=np.max(abs(changed[V].values-out[V].values),axis=(1,2))
    assert effects[0]==pytest.approx(1.75/width) and np.all(effects[1:]==0)
    null=ds.copy(deep=True);null[V].values[:]+=20.
    placebo,_=execute(ctx(null,q,g),*n);np.testing.assert_allclose(placebo[V],out[V],atol=1e-11)
    reopen(out)
    print(json.dumps(dict(case="10-021",variant=alt,A_compute_K=float(effects[0]),samples_per_group=width,
                          groups=4,readback=True,raw_geometry_null=True,phased_state_only=True)))


@lru_cache(maxsize=2)
def _qdm_case(alt):
    ds,q,g=input_data(alt)
    hist,early,_=input_data(alt,earlier=True)
    # Native station data and independent target instruments share physical
    # weather, but the fixture does not build measurements from A output.
    days=np.arange(hist.sizes["time"],dtype=float)[:,None,None]
    y,x=np.meshgrid(g.lat.values,g.lon.values,indexing="ij")
    common_weather=284.+.032*days+1.4*np.sin(days*.277+.18*alt)
    instruments=common_weather+.73+.72*(y-34.)+.38*(x-109.)**2+.11*np.sin(days*.39+y+x)
    ref=xr.Dataset({V:(("time","lat","lon"),instruments,{**ds[V].attrs,"spatial_semantics":"point"})},
              coords=dict(time=hist.time,lat=g.lat,lon=g.lon),
              attrs=dict(source_id="different original surveyed centre sensors",source_role="measured",
                         ecodata_resource_provenance="measured",split="train",crs="EPSG:4326",time_basis="UTC",
                         ecodata_resource_role="training_reference",ecodata_resource_for=ds.attrs["source_id"]))
    hist.attrs.update(split="train",ecodata_resource_role="historical_simulation")
    return ds,q,g,{"historical_simulation":hist,"training_reference":ref,EARLIER:early}


def qdm_case(alt):
    d,q,g,prior=_qdm_case(alt)
    return d.copy(deep=True),q.copy(deep=True),g.copy(deep=True),{k:x.copy(deep=True) for k,x in prior.items()}


@pytest.mark.parametrize("alt",[0,1])
def test_linear_three_roles_actual_later_values_and_earlier_independent_qdm(alt):
    d,q,g,r=qdm_case(alt);c=ctx(d,q,g,prior_resources=r)
    n=graph(LINEAR,QDM,replay_training_prefix=True,nquantiles=10)
    out,trace=execute(c,*n)
    proof=trace[-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    assert not proof["application_values_used_for_fitting"] and not proof["used_acceptance_labels_for_fitting"]
    assert proof["application_unlabelled_distribution_used_for_adjustment"]
    base=rerun_each(c,LINEAR)
    assert float(abs(out[V]-base).max())>.4
    m=q.copy();m.loc[(m.time==d.time.values[2]) & (m.latitude.between(34.1,34.9)),"value"]+=2.05
    changed,_=execute(ctx(d,m,g,prior_resources=r),*n)
    ref=r["training_reference"].copy(deep=True);ref[V].values[:]+=.48
    informed,_=execute(ctx(d,q,g,prior_resources={**r,"training_reference":ref}),*n)
    aa=float(abs(changed[V]-out[V]).max());bb=float(abs(informed[V]-out[V]).max())
    assert aa>.3 and bb==pytest.approx(.48)
    reopen(out)
    print(json.dumps(dict(case="10-024",variant=alt,A_only_K=aa,earlier_independent_K=bb,
                          early=r["historical_simulation"].sizes["time"],app=d.sizes["time"],readback=True)))


@pytest.mark.parametrize("method,consumer,i",[(BARNES,SERIES,"09-083"),(CRESSMAN,RASTER,"09-088")])
@pytest.mark.parametrize("alt",[0,1])
def test_nonnegative_positive_measured_concentrations_need_no_new_kernel(method,consumer,i,alt):
    d,q,g=input_data(alt,pm=True,single=method==CRESSMAN);c=ctx(d,q,g)
    n=graph(method,consumer)
    with pytest.raises(DAGError) as hit:
        execute(c,*n)
    assert hit.value.details["kind"]=="no_new_information",str(hit.value)
    rows=hit.value.details["no_operation"]
    assert rows["retained_values"]==(9 if method==CRESSMAN else 9*len(d.time))
    assert rows["executed"] is False
    f=(rerun_each(c,method).to_dataset(name=V) if method==BARNES else execute(c,n[0])[0])
    assert (f[V]>0).all()
    np.testing.assert_array_equal(np.maximum(f[V],0),f[V])
    reopen(f)
    q=q.copy();q.loc[q.index[0],"value"]=-.5
    with pytest.raises(ValueError,match="negative|nonnegative"):
        execute(ctx(d,q,g),*n)
    print(json.dumps(dict(case=i,variant=alt,kept_values=f[V].size,readback=True,skipped_B=True,
                         chronological=method==BARNES,typed_reason=rows["reason_code"])))


@pytest.mark.parametrize("fault",["missing_day","held_row","changed_station","unverified_as_day_average"])
def test_daily_barnes_requires_original_same_hour_complete_nonheld_cohorts(fault):
    ds,q,g=input_data(0)
    n=graph(BARNES,STATS,statistic="mean",target_frequency="6D",temporal_semantics="state")
    if fault=="missing_day":q=q.loc[q.time!=ds.time.values[4]].copy()
    if fault=="held_row":q.loc[q.index[2],"split"]="holdout"
    if fault=="changed_station":q.loc[q.index[3],"latitude"]+=.05
    if fault=="unverified_as_day_average":n[-1]["parameters"]["temporal_semantics"]="interval_mean"
    with pytest.raises(ValueError,match="actual UTC anchor|protected|measured|same fixed|instantaneous daily state"):
        execute(ctx(ds,q,g),*n)


@pytest.mark.parametrize("fault",["held","station_identity","station_locations","unsupported_cell_mean","late"])
def test_linear_qdm_rejects_prior_invented_measurements_and_held(fault):
    d,q,g,params=qdm_case(0)
    if fault=="held":params["training_reference"].attrs["split"]="holdout"
    if fault=="station_identity":params[EARLIER].attrs["source_id"]=q.attrs["source_id"]
    if fault=="station_locations":params[EARLIER].loc[params[EARLIER].station_id=="independent-3","latitude"]+=.003
    if fault=="unsupported_cell_mean":params["training_reference"][V].attrs["spatial_semantics"]="cell_mean"
    if fault=="late":
        d=d.assign_coords(time=d.time-np.timedelta64(2400,"D"))
        d.time.attrs.update(timezone="UTC",time_basis="UTC")
        q.time=q.time-pd.Timedelta(days=2400)
    with pytest.raises(ValueError,match="split=train|distinct identities|same measured station|independent fixed sensor|UTC anchor|before|spatial_semantics"):
        execute(ctx(d,q,g,prior_resources=params),*graph(LINEAR,QDM,replay_training_prefix=True,nquantiles=10))
