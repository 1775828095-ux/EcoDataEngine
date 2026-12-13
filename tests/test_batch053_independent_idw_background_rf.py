"""An IDW modeled predictor consumes no B labels; B fits a checked independent network."""
from dataclasses import replace
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_rf_pchip_background import RESOURCE,IDW_NAME
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup as independent,V,T,RESOURCE as GP_RESOURCE

from test_batch053_registered_station_roles import A,B,V,RESOURCE,IDW_NAME,input_tables

def proposal(folder, *, edit=None, fault=None):
    folder.mkdir()
    c,base,a,b=input_tables()
    base.to_netcdf(folder/"a-root-model.nc")
    root_identity=base.attrs["source_id"]
    if edit=="A": a.loc[8:13,"value"]+=1.08
    if edit=="B": b.loc[4,"value"]+=.62
    if fault=="wrong_time": b["time"]+=pd.Timedelta(minutes=17)
    if fault=="same_id": b.loc[5,"station_id"]=a.station_id.iloc[5]
    if fault=="same_site": b.loc[5,["latitude","longitude"]]=a.loc[5,["latitude","longitude"]].to_numpy()
    if fault=="same_source": b.attrs["source_id"]=a.attrs["source_id"]
    if fault=="held_B":
        b["partition"]="train"
        b.loc[0,"partition"]="holdout"
    if fault=="bad_qc": b.loc[0,"qc_flag"]="INVALID"
    for table,role,filename in ((a,"observations","b-original-fit-A.nc"),(b,RESOURCE,"c-independent-B.nc")):
        if role==RESOURCE and fault=="missing": continue
        archive=table_dataset(table,crs="EPSG:4326").assign_attrs(
            table.attrs,ecodata_resource_role=role,ecodata_resource_for=root_identity,
            ecodata_resource_variable=V,ecodata_resource_provenance="measured",split="train")
        archive.to_netcdf(folder/filename)
        if role==RESOURCE and fault=="ambiguous":
            archive.assign_attrs(source_id="a separate ambiguous second response network").to_netcdf(folder/"z-ambiguous.nc")
    scan,_=Scanner().scan(folder)
    approved={};root=None
    for i,row in enumerate(scan["rows"],1):
        for j,field in enumerate(row["fields"],1):
            fid=f"D{i}.F{j}"
            approved[fid]={"variable_name":field["name"],"header":field.get("original_header",field["name"])}
            if row["name"]=="a-root-model.nc" and field["name"]==V: root=fid
    assert root
    protocol=make_field_workflow_protocol(scan,{"fields":[root]},{},approved)
    assert len(protocol["sources"])==1
    include_training_resources(scan,protocol,approved)
    req={"variable":V,"graph":{"nodes":[dict(id="A",algorithm=A[1],parents=[root],parameters={}),
              dict(id="B",algorithm=B[1],parents=["A"],parameters={})],"output":"B"}}
    option=field_workflow_option(req,{"id":"native-IDW-to-independent-checked-background-RF","field_workflow_protocol":protocol})
    return scan,option,base


def product(scan,option,base):
    verify(scan,[option])
    assert option.get("field_trial_passed"),option.get("field_trials")
    assert option["_workflow_snapshot_graph"]["resources"]==option["resource_bindings"]
    assert option["sample_plan"]["status"]=="native_trial_only"
    result=selected_result(scan,option)
    report,=result["original_report"]
    assert report["quality"]=="QUALITY_ACCEPTED" and report["output_read_back"] and "formal_acceptance" not in report
    t=next(step for step in report["trace"] if step["operation"]==B[1])
    receipt=next(port["metadata"]["report"] for port in t["outputs"].values() if "report" in port["metadata"])
    assert receipt["actual_distinct_IDW_station_cohorts"] and receipt["features"]==[IDW_NAME]
    (_,payload),=result["files"]
    with xr.open_dataset(BytesIO(payload)) as loaded:
        assert loaded.time.values==base.time.values and loaded.time.ndim==0
        assert loaded[V].attrs["source_role"]=="model_estimate"
        return loaded[V].values.copy(),report


def test_ordinary_exact_roles_scanned_and_no_manually_declared_ports(tmp_path):
    s,o,b=proposal(tmp_path/"base")
    receipts={(x["node"],x["role"],x["field"]) for x in o["automatic_connections"]}
    assert {(n,r) for n,r,f in receipts}=={("A","observations"),("B",RESOURCE)}
    assert all(not n["parameters"] for n in o["graph"]["nodes"])
    ordinary,_=product(s,o,b)
    first,_=product(*proposal(tmp_path/"changed-A",edit="A"))
    second,_=product(*proposal(tmp_path/"changed-B",edit="B"))
    assert np.max(abs(first-ordinary))>.06 and np.max(abs(second-ordinary))>.03


@pytest.mark.parametrize('fault',['missing','ambiguous'])
def test_no_guessing_station_cohorts(tmp_path,fault):
    with pytest.raises(ValueError,match='未找到唯一'):
        proposal(tmp_path/'rejected',fault=fault)


@pytest.mark.parametrize('fault',['wrong_time','same_source','same_id','same_site','held_B','bad_qc'])
def test_wrong_overlapping_or_protected_roles_are_not_rejected_only_on_final_readback(tmp_path,fault):
    scan,option,_=proposal(tmp_path/'rejected',fault=fault)
    verify(scan,[option]);assert not option["field_trial_passed"]


def test_no_fitting_on_protected_acceptance_phase(tmp_path):
    scan,option,_=proposal(tmp_path/'base')
    with ExitStack() as stack,pytest.raises(ValueError,match='冻结验收分区'):
        bind_workflow_inputs(scan,option["field_bindings"],option["graph"],stack,resources=option["resource_bindings"],
             variable=V,registry=platform_registry(),sample_phase="acceptance")


def test_ordinary_frozen_role_does_not_replace_selected_original_file(tmp_path):
    folder=tmp_path/"initial"
    scan,option,_=proposal(folder)
    verify(scan,[option]);assert option["field_trial_passed"]
    with (folder/"c-independent-B.nc").open("ab") as target:
        target.write(b"tracked original changed after development trial")
    with pytest.raises(ValueError,match="变化|changed|重新"):
        selected_result(scan,option)
