"""Ordinary Desktop verification for an already counted registered RF→EDK edge."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.io.structures import table_dataset
from test_batch048_exact_background_rf_edk import RA,RB,RESOURCE,VAR,PHYSICAL,inputs


def proposal(folder, *, edit=None, fault=None):
    folder.mkdir()
    c,base,a,b=inputs()
    base.to_netcdf(folder/"a-root-model.nc")
    root_identity=base.attrs["source_id"]
    if edit=="A":
        a.loc[10:18,"value"]+=.91
    if edit=="B":
        b.loc[5,"value"]+=.63
    if fault=="wrong_time":
        b["time"]+=pd.Timedelta(minutes=17)
    if fault=="same_id":
        b.loc[5,"station_id"]=a.station_id.iloc[5]
    if fault=="same_site":
        b.loc[5,["latitude","longitude"]]=a.loc[5,["latitude","longitude"]].to_numpy()
    if fault=="same_source":
        b.attrs["source_id"]=a.attrs["source_id"]
    if fault=="held_B":
        b["partition"]="train"
        b.loc[0,"partition"]="holdout"
    if fault=="held_A":
        a.loc[0,"split"]="holdout"
    if fault=="bad_qc":
        b.loc[0,"qc_flag"]="INVALID"
    for table,role,filename in ((a,"observations","b-fit-A.nc"),(b,RESOURCE,"c-measured-B.nc")):
        if role==RESOURCE and fault=="missing":
            continue
        original=table_dataset(table,crs="EPSG:4326").assign_attrs(
            table.attrs,ecodata_resource_role=role,ecodata_resource_for=root_identity,
            ecodata_resource_variable=VAR,ecodata_resource_provenance="measured",split="train")
        original.to_netcdf(folder/filename)
        if role==RESOURCE and fault=="ambiguous":
            original.assign_attrs(source_id="a separate ambiguous second response network").to_netcdf(folder/"z-ambiguous.nc")
    aux=c.auxiliaries[0].copy()
    aux.attrs.update(ecodata_resource_role="auxiliary",ecodata_resource_for=root_identity,ecodata_resource_variable=VAR,
                     ecodata_resource_provenance="model_estimate",source_role="model_estimate",split="train")
    aux["background_pm"].attrs.update(physical_variable=PHYSICAL,spatial_semantics="grid_estimate")
    if fault=="wrong_covariate_time":
        aux=aux.assign_coords(time=aux.time.values+np.timedelta64(14,"m"))
    if fault=="wrong_covariate_quantity":
        aux["background_pm"].attrs.update(physical_variable="air_temperature")
    if fault=="held_covariate":
        # With multiple original columns select the actual explicit quantity,
        # not the partition column, so the real reader checks held labels.
        aux=aux.rename({"background_pm":VAR})
        aux["split"]=(("lat",),["holdout",*["train"]*(len(aux.lat)-1)])
    aux.to_netcdf(folder/"d-original-covariate.nc")
    if fault=="ambiguous_covariate":
        aux.assign_attrs(source_id="another explicitly linked original model covariate").to_netcdf(folder/"z-second-covariate.nc")

    scan,_=Scanner().scan(folder)
    fields={}
    root=None
    for i,r in enumerate(scan["rows"],1):
        for j,f in enumerate(r["fields"],1):
            fid=f"D{i}.F{j}"
            fields[fid]={"variable_name":f["name"],"header":f.get("original_header",f["name"])}
            if r["name"]=="a-root-model.nc" and f["name"]==VAR:
                root=fid
    assert root is not None
    # The task starts with the application field alone. These are approved
    # scanner fields, not manually-entered graph ports or resource bindings.
    protocol=make_field_workflow_protocol(scan,{"fields":[root]},{},fields)
    assert len(protocol["sources"])==1
    include_training_resources(scan,protocol,fields)
    recommendation={"variable":VAR,"graph":{"nodes":[
        dict(id="A",algorithm=RA[1],parents=[root],parameters={}),
        dict(id="B",algorithm=RB[1],parents=["A"],parameters={}),
    ],"output":"B"}}
    option=field_workflow_option(recommendation,{"id":"ordinary-bound-B48-072-probe","field_workflow_protocol":protocol})
    return scan,option,base


def product(scan,option,base):
    verify(scan,[option])
    assert option.get("field_trial_passed"),option.get("field_trials")
    assert option["_workflow_snapshot_graph"]["resources"]==option["resource_bindings"]
    assert option["sample_plan"]["status"]=="native_trial_only"
    result=selected_result(scan,option)
    report,=result["original_report"]
    assert report["quality"]=="QUALITY_ACCEPTED" and report["output_read_back"]
    assert "formal_acceptance" not in report
    t=next(step for step in report["trace"] if step["operation"]==RB[1])
    diag=next(port["metadata"]["report"] for port in t["outputs"].values() if "report" in port["metadata"])
    assert diag["method"]=="external_drift_kriging" and diag["actual_verified_rf_drift"]
    assert diag["parent_numeric_values_used"] and diag["disjoint_original_surface_fit"]
    (_,payload),=result["files"]
    with xr.open_dataset(BytesIO(payload)) as loaded:
        assert loaded.time.values==base.time.values and loaded.time.ndim==0
        assert loaded[VAR].attrs["source_role"]=="model_estimate"
        assert "uncertainty" not in loaded
        return loaded[VAR].values.copy(),report


def test_ordinary_auto_finds_distinct_checked_sources_and_both_values_are_used(tmp_path):
    scan,option,base=proposal(tmp_path/"baseline")
    connections={(x["node"],x["role"]):x["field"] for x in option["automatic_connections"]}
    assert set(connections)=={("A","observations"),("A","auxiliary"),("B",RESOURCE)}
    assert len(set(connections.values()))==3
    assert all(not n["parameters"] for n in option["graph"]["nodes"])
    z,_=product(scan,option,base)
    a,_=product(*proposal(tmp_path/"A-only",edit="A"))
    b,_=product(*proposal(tmp_path/"B-only",edit="B"))
    assert float(np.abs(z-a).max())>.15
    assert float(np.abs(z-b).max())>.55


@pytest.mark.parametrize("fault",["missing","ambiguous","ambiguous_covariate"])
def test_ordinary_does_not_guess_independent_measurement_file(tmp_path,fault):
    with pytest.raises(ValueError,match="未找到唯一"):
        proposal(tmp_path/"failed",fault=fault)


@pytest.mark.parametrize(("fault","why"),[
    ("wrong_time","actual model UTC"),("same_id","disjoint"),("same_site","disjoint"),("same_source","separately named"),
    ("held_A","保护行"),("held_B","保护行"),("bad_qc","不能静默过滤"),
    ("wrong_covariate_time","必须为同物理量"),("wrong_covariate_quantity","必须为同物理量"),
    ("held_covariate","不能用验收资料"),
])
def test_ordinary_rejects_wrong_native_support_or_reused_measured_cohorts(tmp_path,fault,why):
    scan,option,_=proposal(tmp_path/"negative",fault=fault)
    verify(scan,[option])
    assert not option["field_trial_passed"]
    assert why in option["field_trials"][-1]["failure"]["reason"],option["field_trials"]


def test_ordinary_refuses_to_bind_either_fit_on_frozen_acceptance(tmp_path):
    scan,option,_=proposal(tmp_path/"original")
    with ExitStack() as stack, pytest.raises(ValueError,match="冻结验收分区"):
        bind_workflow_inputs(scan,option["field_bindings"],option["graph"],stack,resources=option["resource_bindings"],
                             variable=VAR,registry=platform_registry(),sample_phase="acceptance")



def test_ordinary_select_does_not_replace_the_verified_files(tmp_path):
    folder=tmp_path/"scan-once"
    scan,option,_=proposal(folder)
    verify(scan,[option])
    assert option["field_trial_passed"]
    with (folder/"c-measured-B.nc").open("ab") as changed:
        changed.write(b"source changed after trial")
    with pytest.raises(ValueError,match="变化|changed|重新"):
        selected_result(scan,option)
