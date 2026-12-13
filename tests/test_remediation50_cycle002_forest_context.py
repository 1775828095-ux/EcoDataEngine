"""Use real model support, exercise the forest only where a parent genuinely has gaps."""
from dataclasses import replace
from io import BytesIO
import json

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

V="temperature"
CUBIC="spatial.xarray_cubic"
WEIGHTED="fusion.primary_weighted_mean"
B="reconstruction.prior_grid_forest"
VAR_ATTR=dict(units="K",physical_variable="air_temperature",data_kind="continuous",
              spatial_semantics="grid_estimate",temporal_semantics="instantaneous",time_basis="UTC",
              physical_definition="Air temperature at independently modeled native grid centres")
SOURCES=("observed-development-model-one","independent-meteorological-model-two")
RAW_DIMS=("time","lat","lon")


def run(context,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,
         dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def fixture(kind,*,alt=False,mis=False,app_move=0.,training_move=0.,fault=None):
    year=2021 if alt else 2022
    earlier=pd.date_range(f"{year}-06-03T01:00:00",periods=14,freq="h")
    current=pd.date_range(f"{year+3}-09-01T01:00:00",periods=6,freq="h")
    origlat=30.+.01*np.arange(8); origlon=118.+.012*np.arange(8)
    interior=(30.+.0075+.01*np.arange(6),118.+.009+.012*np.arange(6))
    exterior=(30.+.0075+.01*np.arange(8),118.+.009+.012*np.arange(6))
    lat,lon=(exterior if mis else interior) if kind==CUBIC else (origlat,origlon)
    y,x=np.indices((len(origlat),len(origlon)),dtype=float)
    t=np.arange(len(current))[:,None,None]
    vals1=280.12+.19*t+.08*y[None]+.39*x[None]+.91*((x[None]+y[None]+t)%6 >= 3)
    vals2=280.74+.17*t+.11*y[None]+.23*x[None]+.68*((x[None]+2*y[None]+t)%6 >= 3)
    if app_move:
        if kind==CUBIC: vals1[2,5:7,2:5]+=app_move
        else: vals1[2,3,5]+=app_move
    if kind==WEIGHTED and mis:
        for v in (vals1,vals2):v[2,3,4]=np.nan
        vals1[3,2,2]=np.nan # only one A parent missing here; no forest should run here
    def data(val,identity):
        ds=xr.Dataset({V:(RAW_DIMS,val,VAR_ATTR)},coords=dict(time=current,lat=origlat,lon=origlon),
                           attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=identity,source_role="model_estimate"))
        ds.time.attrs["time_basis"]="UTC"
        return ds
    data1,data2=data(vals1,SOURCES[0]),data(vals2,SOURCES[1])
    ge=xr.Dataset(coords=dict(lat=lat,lon=lon),attrs=dict(crs="EPSG:4326"))
    times=earlier.append(current)
    ay,ax=np.indices((len(lat),len(lon)),dtype=float)
    met=5.+.31*ay[None]+.07*ax[None]+.24*(np.arange(len(times))%12)[:,None,None]
    truth=273.+met*.89+.1*np.sin(ax[None]+ay[None])
    if training_move: truth[:len(earlier),3:6,2:6]+=training_move
    truth[len(earlier):]=np.nan
    aux=xr.Dataset({"predictor":(RAW_DIMS,met,dict(units="1",feature_role="covariate",source_role="simulation")),
        "training_target":(RAW_DIMS,truth,{**VAR_ATTR,"split":"train","source_role":"measured",
                                          "source_id":"independent-prior-areal-observation-archive"})},
        coords=dict(time=times,lat=lat,lon=lon),attrs=dict(source_id="independent-training-covariate-collection",
        crs="EPSG:4326",training_end=str(earlier[-1]),time_basis="UTC"))
    if fault=="future-target":aux.training_target.values[-1,0,0]=278.
    if fault=="wrong-grid":aux=aux.assign_coords(lon=aux.lon+.00002)
    if fault=="wrong-time":aux=aux.assign_coords(time=aux.time.values+np.timedelta64(3,"m"))
    if fault=="held":aux.training_target.attrs["split"]="holdout"
    aux.time.attrs["time_basis"]="UTC"
    sources=(EcoDataBundle(data1),) if kind==CUBIC else (EcoDataBundle(data1),EcoDataBundle(data2))
    params=dict(grid_gap_recovery=True)
    if kind==CUBIC:params["target_grid"]=ge
    c=AlgorithmContext(sources,V,"continuous",auxiliaries=(aux,),parameters=params)
    a=dict(id="a",algorithm=kind,parents=["source:0"] if kind==CUBIC else ["source:0","source:1"],
           parameters={} if kind==CUBIC else dict(primary_index=0,primary_share=.72))
    b=dict(id="b",algorithm=B,parents=["a"],parameters=dict(grid_predictor_features=["predictor"]))
    return c,a,b


def reread(d):
    (name,contents),_=artifact(d,"forest-registered-correct-scope.nc",V)
    with xr.open_dataset(BytesIO(contents)) as reopened:
        np.testing.assert_array_equal(d[V],reopened[V])
        np.testing.assert_array_equal(d.time.values,reopened.time.values)
        if 'prior_grid_forest_recovered' in d:
            np.testing.assert_array_equal(d.prior_grid_forest_recovered,reopened.prior_grid_forest_recovered)


@pytest.mark.parametrize("a",[CUBIC,WEIGHTED])
@pytest.mark.parametrize("alt",[False,True])
def test_ordinary_complete_a_leaves_nothing_for_registered_forest(a,alt):
    c,q,b=fixture(a,alt=alt)
    A=run(c,q).data.dataset
    assert np.isfinite(A[V]).all()
    reread(A)
    with pytest.raises(DAGError,match="没有待补单元") as e:
        run(c,q,b)
    assert e.value.details["no_operation"]["cells_to_reconstruct"]==0 and e.value.trace[-1]["executed"] is False


@pytest.mark.parametrize("a",[CUBIC,WEIGHTED])
@pytest.mark.parametrize("alt",[False,True])
def test_real_gaps_remain_and_archive_does_not_stand_in_for_a(a,alt):
    c,q,b=fixture(a,alt=alt,mis=True)
    A=run(c,q).data.dataset
    miss=np.isnan(A[V].values)
    assert miss.any(),(a,A[V].shape,np.count_nonzero(miss))
    B0=run(c,q,b).data.dataset
    assert np.isfinite(B0[V]).all()
    np.testing.assert_array_equal(B0.prior_grid_forest_recovered,miss)
    np.testing.assert_array_equal(B0[V].values[~miss],A[V].values[~miss])
    c2,*_=fixture(a,alt=alt,mis=True,app_move=1.89)
    A1=run(c2,q).data.dataset
    B1=run(c2,q,b).data.dataset
    diff=(B1[V]-B0[V]).values
    np.testing.assert_allclose(diff[~miss],(A1[V]-A[V]).values[~miss],atol=0,rtol=0)
    # Stock "fill gaps" B does not yet use A as a feature: its genuinely
    # new estimate is unaffected by a local A-only perturbation.
    assert np.max(abs(diff[~miss]))>.2
    assert np.max(abs(diff[miss]))==pytest.approx(0.)
    archive=run(fixture(a,alt=alt,mis=True,training_move=1.5)[0],q,b).data.dataset
    np.testing.assert_array_equal(archive[V].values[~miss],B0[V].values[~miss])
    assert np.max(abs((archive[V]-B0[V]).values[miss]))>.03
    reread(B0)
    print(json.dumps(dict(original_id="02-074" if a==CUBIC else "02-084",alternate=alt,gaps=int(miss.sum()),
            A_local_kept_values_max=float(np.max(abs(diff[~miss]))),A_effect_on_B_new=0.,
            independent_archive_moves_B_new=float(np.max(abs((archive[V]-B0[V]).values[miss]))),NC=True)))

@pytest.fixture
def qualified_history():
    """Two separate observation cohorts and matching original earlier model supports."""
    from ecodata.algorithms.prior_grid_live_neighbors import ARCHIVE, DECLARED, NATIVE
    def prepared(a, *, alt=False, move=0., past_perturb=0., fault=None):
        c,q,b=fixture(a,alt=alt,mis=True,app_move=move)
        original=c.sources[0].dataset
        aux=c.auxiliaries[0].copy(deep=True)
        aux.attrs[ARCHIVE]=DECLARED
        aux.predictor.attrs["source_id"]="independent-original-specific-humidity"
        n=14
        t=np.arange(n)[:,None,None]
        yy,xx=np.indices((original.sizes["lat"],original.sizes["lon"]),dtype=float)
        slope=.37 if alt else .32
        # Hidden physical field; independent observations have a distinct
        # response and are never made from the upstream computed values.
        def meteorology(y,x):
            return 279.4+.43*t+slope*x+.11*y+1.62*np.sin(.56*t+.47*y-.41*x)
        prior=[meteorology(yy,xx)+.34+.14*np.sin(.73*xx),
               meteorology(yy,xx)-.2+.23*np.cos(.22*yy)]
        if a==WEIGHTED:
            for z in prior:z[4,3,4]=np.nan  # real earlier weighted joint gap excluded from seed
        ey=(aux.lat.values-original.lat.values[0])/.01
        ex=(aux.lon.values-original.lon.values[0])/.012
        earth=meteorology(ey[:,None],ex[None,:])
        label=282.+1.48*(earth-282.)+.08*np.cos(.51*t+ex[None,None,:])
        label[:,2:6,2:6]+=past_perturb
        aux.training_target.values[:n]=label
        aux=aux.assign_coords(history_time=aux.time.values[:n],native_lat=original.lat.values,native_lon=original.lon.values)
        for i, bundle in enumerate(c.sources):
            aux[f"parent_history_model_{i}"]=(NATIVE,prior[i],{**VAR_ATTR,"split":"train",
                    "source_id":bundle.dataset.attrs["source_id"],"source_role":"historical_simulation"})
        if fault=="reused-original":
            aux.training_target.attrs["source_id"]=original.attrs["source_id"]
        if fault=="held-model":
            aux.parent_history_model_0.attrs["split"]="holdout"
        if fault=="held-observation":
            aux.training_target.attrs["split"]="final_test"
        if fault=="shift-prior":
            aux=aux.assign_coords(history_time=aux.history_time.values+np.timedelta64(1,"m"))
        if fault=="future-label":
            aux.training_target.values[-1,2,2]=285.
        if fault=="moved-grid":
            aux=aux.assign_coords(native_lon=aux.native_lon+.00005)
        if fault=="disconnected":
            # All independent application features unavailable for the only
            # actual active hole; no data is fabricated to replace them.
            aux.predictor.values[n:]=np.nan
        if fault=="alias-peer" and a==WEIGHTED:
            c=replace(c,sources=(c.sources[0],
                 EcoDataBundle(c.sources[1].dataset.assign_attrs(source_id=c.sources[0].dataset.attrs["source_id"]))))
        return replace(c,auxiliaries=(aux,)),q,b
    return prepared


@pytest.mark.parametrize("a",[CUBIC,WEIGHTED])
@pytest.mark.parametrize("alt",[False,True])
def test_verified_history_measures_A_only_on_new_forest_cells(qualified_history,a,alt):
    from ecodata.algorithms.prior_grid_live_neighbors import FEATURE, ARCHIVE, NATIVE
    c,q,b=qualified_history(a,alt=alt)
    before=run(c,q).data.dataset
    missing=~np.isfinite(before[V].values)
    baseline=run(c,q,b)
    out=baseline.data.dataset
    assert np.array_equal(np.isnan(out[V].values),np.zeros_like(missing))
    np.testing.assert_array_equal(out.prior_grid_forest_recovered,missing)
    np.testing.assert_array_equal(out[V].values[~missing],before[V].values[~missing])
    try_c,*_=qualified_history(a,alt=alt,move=1.89)
    actual_a=run(try_c,q).data.dataset
    np.testing.assert_array_equal(actual_a[V].isnull(),missing)
    moved=run(try_c,q,b).data.dataset
    diff=np.abs((moved[V]-out[V]).values[missing]).max()
    assert diff>.05
    actual_a_contrast=np.max(abs((actual_a[V]-before[V]).values[~missing]))
    assert actual_a_contrast>.2
    # Holding actual A input entirely fixed, change only earlier independent
    # truth. The different grid predictions cannot alter retained A values.
    archive,*_=qualified_history(a,alt=alt,past_perturb=1.7)
    shift=run(archive,q,b).data.dataset
    np.testing.assert_array_equal(shift[V].values[~missing],out[V].values[~missing])
    archive_delta=np.max(abs((shift[V]-out[V]).values[missing]))
    assert archive_delta>.05
    no_parent_history=c.auxiliaries[0].drop_dims(list(NATIVE))
    no_parent_history.attrs.pop(ARCHIVE)
    independent=run(replace(c,auxiliaries=(no_parent_history,)),q,b).data.dataset
    bypass_delta=np.max(abs((independent[V]-out[V]).values[missing]))
    assert bypass_delta>.05
    n=baseline.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    p=n["verified_live_parent_neighbour_replay"]
    assert n["features"]==["predictor",FEATURE] and p["operation"]==a and p["prior_A_replayed"]
    assert n["reference_used"] is False and p["held_or_current_targets_used"] is False
    assert p["live_neighbor_cells"]==missing.sum()
    reread(out);reread(moved)
    print(json.dumps(dict(original_id="02-074" if a==CUBIC else "02-084",alternate=alt,actual_fixed_gap_mask=int(missing.sum()),
                           live_A_local_contrast=float(actual_a_contrast),A_only_B_new_K=float(diff),
                           earlier_measured_only_B_new_K=float(archive_delta),without_A_feature_changes_B_new_K=float(bypass_delta),
                           unchanged_retained_original_A=True,same_UTC=True,NC=True)))


@pytest.mark.parametrize("a",[CUBIC,WEIGHTED])
@pytest.mark.parametrize("fault,message",[
    ("reused-original","independent original"),("held-model","unscored earlier"),
    ("held-observation","independent original"),("shift-prior","exact earlier"),
    ("future-label","future target"),("moved-grid","same geometry"),
    ("disconnected","both genuine live"),
])
def test_forest_context_refuses_wrong_clock_roles_and_fake_predictors(qualified_history,a,fault,message):
    c,q,b=qualified_history(a,fault=fault)
    with pytest.raises(DAGError,match=message):
        run(c,q,b)


@pytest.mark.parametrize("a",[CUBIC,WEIGHTED])
def test_archive_excludes_fabricated_current_parent(qualified_history,a):
    c,q,b=qualified_history(a)
    upstream=run(c,q).data.dataset
    with pytest.raises(DAGError,match="actual direct"):
        run(replace(c,sources=(EcoDataBundle(upstream),)),dict(b,parents=["source:0"]))


def test_weighted_refuses_duplicated_original_native_source(qualified_history):
    c,q,b=qualified_history(WEIGHTED,fault="alias-peer")
    with pytest.raises(DAGError,match="independent original"):
        run(c,q,b)


def test_raw_user_field_cannot_forge_executor_reserved_neighbour_history():
    from ecodata.algorithms.prior_grid_live_neighbors import FEATURE, INTERNAL
    c,q,b=fixture(CUBIC,mis=True)
    aux=c.auxiliaries[0].assign({FEATURE:c.auxiliaries[0].predictor.assign_attrs(units="K",feature_role="covariate")})
    fake=replace(c,auxiliaries=(aux,),parameters={**c.parameters,INTERNAL:{"verified":True}})
    with pytest.raises(DAGError,match="reserved live A predictor"):
        run(fake,q,dict(b,parameters=dict(grid_predictor_features=[FEATURE])))
