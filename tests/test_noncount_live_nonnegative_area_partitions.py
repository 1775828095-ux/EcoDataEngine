"""Exact C5-v2 scope vs protected labels, model inference and isolated scoring."""
from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import ValidationError
from ecodata.desktop import workflow_sampling as sampling
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.scan import Scanner
from test_batch021_history_output_directions import graph
from test_batch024_prior_exact_spatial import backend_report
from test_remediation50_cycle001_spatial import actual, context, put, op, netcdf, COARSE, REG
from test_remediation50_cycle002_spatial import particulate
from test_remediation50_cycle004_spatial import timed_particulate
from test_remediation50_cycle005_spatial import identity_target

A=op("A","constraint.series_nonnegative")
B=op("B","spatial.xarray_mean","A")
VAR="pm25"


def fixture():
    d=timed_particulate("cell_mean").assign(lat_bounds=particulate().lat_bounds,lon_bounds=particulate().lon_bounds)
    t=identity_target(COARSE,"separately surveyed coarse reporting cells")
    for axis in ("lat","lon"):
        b=d[d[axis].attrs["bounds"]].transpose(axis,...).values
        t[axis+"_bounds"]=((axis,"bounds"),np.column_stack((b[::2,0],b[1::2,1])))
        t[axis].attrs["bounds"]=axis+"_bounds"
    c=context(d,COARSE,var=VAR,unit="ug/m3",more={"nonnegative":True},parameters={"target_grid":t})
    return d,t,c


def as_labeled(d, labels, *, name="split"):
    return d.assign({name:("time",np.asarray(labels))})


def field(c,d):
    result=actual(put(c,d),A,B)
    info=backend_report(result,B[1])
    assert info["verified_live_nonnegative_parent"] and info["destination_area_statistic_verified"]
    return result.data.dataset


def test_direct_area_rejects_protected_input_role_values_and_preserves_legitimate_predictors():
    d,_,c=fixture()
    natural=field(c,d)
    train=field(c,as_labeled(d,["train"]*3))
    np.testing.assert_array_equal(train[VAR],natural[VAR])
    valid=field(c,as_labeled(d,["train","development","forecast"],name="data_role"))
    np.testing.assert_array_equal(valid[VAR],natural[VAR])
    options=[
      as_labeled(d,["train","holdout","train"]),
      as_labeled(d,["train"," HOLDOUT ","train"]).set_coords("split"),
      as_labeled(d,["train","formal","development"],name="partition"),
      as_labeled(d,[b"train",b"validation",b"train"]),
      d.assign(data_split=xr.DataArray("test")),
      as_labeled(d,["holdout"]*3),
    ]
    for bad in options:
        assert bad.attrs==d.attrs and bad[VAR].attrs==d[VAR].attrs
        with pytest.raises(ValidationError,match="explicitly protected evaluation rows"):
            field(c,bad)
    ambiguous=d.assign(data_split=(("time","lat"),np.full((3,8),"train")))
    with pytest.raises(ValidationError,match="unambiguous scalar or per-UTC"):
        field(c,ambiguous)
    stale=as_labeled(d,[0,1,0])
    with pytest.raises(ValidationError,match="unambiguous scalar or per-UTC"):
        field(c,stale)
    netcdf(train,VAR)
    print("DIRECT_ROLE_GUARD_REFUSES_PROTECTED_OR_AMBIGUOUS_LABELLED_MODELED_INPUTS; NO_PRODUCT; ALL_TRAIN_AND_UNMARKED_IDENTICAL")


def test_public_and_lower_level_preflight_are_not_bypassable_with_phase_labels(monkeypatch):
    from ecodata.algorithms import pipeline, autonomous_decision
    from ecodata.algorithms.registered_graph import execute_field_graph

    d,_,c=fixture()
    held=as_labeled(d,["train","holdout","train"])
    active=put(c,held)
    attempts=[
      active,
      replace(active,parameters={**active.parameters,"phase":"acceptance","sample_phase":"acceptance"}),
      replace(active,parameters={**active.parameters,"phase":"application","data_phase":"full"}),
    ]
    def forbidden(*a,**k):
        pytest.fail("Value/QC or a kernel was visited before the metadata-only role block")
    monkeypatch.setattr(pipeline,"_input_quality",forbidden)
    monkeypatch.setattr(autonomous_decision.Executor,"execute",forbidden)
    for ctx in attempts:
        with pytest.raises(ValidationError,match="explicitly protected evaluation rows"):
            actual(ctx,A,B)
        with pytest.raises(DAGError,match="explicitly protected evaluation rows"):
            execute_field_graph(graph(A,B),REG,ctx,phase="acceptance")
    print("METADATA_ONLY_PUBLIC_AND_LOWER_LEVEL_ROLE_PREFLIGHT; NEVER_REACHED_RAW_QC_OR_KERNEL; PHASE_OVERRIDE_REFUSED")


def test_preflight_does_not_extend_to_unrelated_recipe():
    from ecodata.algorithms.projected_timed_area_mean import check_requested_raw_pair

    d,_,c=fixture()
    protected=put(c,as_labeled(d,["train","holdout","train"]))
    check_requested_raw_pair(protected,graph(A))
    check_requested_raw_pair(replace(protected,parameters={}),graph(A,B))
    assert check_requested_raw_pair(protected,dict(nodes=[],output="missing")) is None


@pytest.mark.parametrize(("scope", "key", "value"), [
    ("row", "data_role", "validation_reference"),
    ("row", "ecodata_resource_role", "acceptance_reference"),
    ("row", "role", "test"),
    ("dataset", "protected", True),
    ("field", "workflow_resource_role", "reference"),
    ("coordinate", "dataset_split", "heldout"),
])
def test_area_rejects_all_reserved_reference_declarations_before_execution(scope, key, value):
    from ecodata.algorithms.registered_graph import execute_field_graph

    source, _, ctx = fixture()
    if scope == "row":
        source = as_labeled(source, ["train", value, "train"], name=key)
    else:
        marked = {"dataset": source, "field": source[VAR], "coordinate": source.time}[scope]
        marked.attrs[key] = value
    with pytest.raises(DAGError, match="explicitly protected evaluation rows"):
        execute_field_graph(graph(A,B), REG, put(ctx,source))


def assign_calendar_day_fixture(d,days=21):
    first=np.datetime64("2024-07-01","ns")
    stamps=first+np.arange(days)*np.timedelta64(1,"D")
    physical=d[VAR].isel(time=0,drop=True)
    cube=physical.expand_dims(time=xr.DataArray(stamps,dims="time",attrs=dict(timezone="UTC",bounds="time_bounds")))
    cube.data=cube.values+.14*np.arange(days)[:,None,None]
    q=d.drop_dims("time").assign({VAR:cube})
    q["time_bounds"]=(("time","bounds"),np.column_stack([stamps,stamps+np.timedelta64(1,"D")]))
    q.time.attrs.update(timezone="UTC",bounds="time_bounds")
    q.time.encoding["units"]=q.time_bounds.encoding["units"]="days since 2024-07-01"
    return q


def ids(scan):
    found={}
    wanted={"model.nc":VAR,"target.nc":"approved_geometry","reference.nc":VAR}
    for i,row in enumerate(scan["rows"],1):
        for j,f in enumerate(row["fields"],1):
            if f["name"]==wanted.get(row["name"]):
                found[row["name"]]=f"D{i}.F{j}"
    return found


def test_true_formal_predictors_remain_separate_from_held_scoring_labels(tmp_path,monkeypatch):
    d,g,c=fixture()
    d=assign_calendar_day_fixture(d)
    g=g.assign(approved_geometry=xr.DataArray(np.zeros((4,4)),dims=("lat","lon"),attrs={"units":"1"}))
    g.to_netcdf(tmp_path/"target.nc")
    d.to_netcdf(tmp_path/"model.nc")
    print("UNMARKED_FORECAST_SOURCE_ID",d.attrs["source_id"])
    # Independent scoring artifact with the exact physical target support,
    # not accepted into the graph. Controlled truth differs by exactly 0.6.
    area=np.diff(np.sin(np.deg2rad(d.lat_bounds.transpose("lat",...).values)),axis=1)*np.ones((1,8))
    weights=area.reshape(4,2,4,2).sum((1,3))
    oracle=(np.maximum(d[VAR].values,0.)*area).reshape(len(d.time),4,2,4,2).sum((2,4))/weights
    ref=xr.Dataset({VAR:(("time","lat","lon"),oracle+.6,dict(d[VAR].attrs))},
                   coords=dict(time=d.time,lat=g.lat,lon=g.lon),
                   attrs=dict(crs="EPSG:4326",source_id="isolated scoring measurement reference",
                              source_role="validation_reference",time_basis="UTC"))
    ref["time_bounds"]=d.time_bounds
    ref=as_labeled(ref,["train"]*14+["holdout"]*7)
    ref.to_netcdf(tmp_path/"reference.nc")
    scan,_=Scanner().scan(tmp_path)
    names=ids(scan)
    binding=dict(id="source:0",field_id=names["model.nc"],variable=VAR)
    reference=dict(id="source:1",field_id=names["reference.nc"],variable=VAR,
                   protected=True,role="validation_reference")
    guarded_row=dict(task="noncount-live-area-role",field_workflow=True,scope=dict(variable=VAR),
        field_bindings=[binding,reference], resource_bindings={"target_grid":names["target.nc"]},
        acceptance_reference=names["reference.nc"],output_requirements={"unit":"ug/m3"},graph=graph(A,B))
    real=sampling.read_window
    calls=[]
    def spy(*a,**k):
        calls.append(bool(k.get("reference")))
        return real(*a,**k)
    monkeypatch.setattr(sampling,"read_window",spy)
    plan=sampling.prepare(scan,guarded_row,REG)
    assert plan.lock and len(plan.lock.days)>=5 and plan.windows
    assert not calls
    model_number=int(names["model.nc"].split(".")[0][1:])-1
    field_number=int(names["model.nc"].split(".")[1][1:])-1
    mr=scan["rows"][model_number]; mf=mr["fields"][field_number]
    with ExitStack() as stack:
        prediction_source=sampling.read_window(mr,mf,stack,plan.lock.window)
    assert calls==[False] and "split" not in prediction_source
    assert set(map(str,prediction_source.time.values.astype("datetime64[D]")))==set(plan.lock.days)
    out=field(c,prediction_source)
    prelim=out[VAR].values.copy()
    assert calls==[False]
    result=sampling.score(scan,guarded_row,plan.lock,out)
    assert calls==[False,True]
    assert result["status"]=="scored" and result["pairs"]==len(plan.lock.days)*16
    assert result["rmse"]==pytest.approx(.6)
    np.testing.assert_array_equal(out[VAR],prelim)
    netcdf(out,VAR)
    # The real development reader does remove the declared held row before
    # an algorithm can see its values, even if it exists alongside predictors.
    alternative=assign_calendar_day_fixture(fixture()[0],days=3)
    alternative=as_labeled(alternative,["train","holdout","train"])
    sub=tmp_path/"separate-role-reader";sub.mkdir()
    alternative.to_netcdf(sub/"model.nc")
    scanning,_=Scanner().scan(sub)
    rr,=scanning["rows"]
    fm=next(x for x in rr["fields"] if x["name"]==VAR)
    with ExitStack() as stack:
        retained=sampling.read_window(rr,fm,stack,sampling.Window("2024-07-01","2024-07-04"))
    np.testing.assert_array_equal(retained.time,alternative.time.isel(time=[0,2]))
    print("ACTUAL_WINDOW_LOADER_EXCLUDES_LABELED_HOLDOUT; INDEPENDENT_FORMAL_SCORE",result)
