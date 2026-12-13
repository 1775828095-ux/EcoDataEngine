import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import service
from ecodata.desktop.field_workflows import resolve_model_preprocessing
from ecodata.desktop.manual_workflows import extend_plan
from ecodata.desktop.recommendations import field_workflow_option
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_authority import SPATIAL, TEMPORAL


def example(tmp_path):
    source = xr.Dataset({"CO": (("y","x"), np.arange(4).reshape(2,2)+1, {
        "units":"kg", "spatial_semantics":"cell_total", "variable_role":"emissions",
        "temporal_semantics":"accumulation", "daily_total_date":"2014-01-01", "time_basis":"UTC"})},
        coords={"x":[.5,1.5],"y":[.5,1.5]},attrs={"crs":"EPSG:6933", "model_preprocessing":"true"})
    target = xr.Dataset({"cells": (("y","x"),np.ones((4,4)))},coords={
        "x":[.25,.75,1.25,1.75], "y":[.25,.75,1.25,1.75]}, attrs={"crs":"EPSG:6933"})
    source.to_netcdf(tmp_path/"a.nc")
    target.to_netcdf(tmp_path/"b.nc")
    scan,_ = Scanner().scan(tmp_path)
    selection = [(i, "primary" if row["name"] == "a.nc" else "target") for i,row in enumerate(scan["rows"])]
    cfg = {"mode":"gridded_emissions", "field_workflow":{"model_preprocessing":True,"operations":[SPATIAL],
                                                         "variable":"CO"}}
    return scan, selection, cfg


def prepare(scan, selection, cfg):
    return service.prepare(scan,selection,"native",{"id":"cmaq"},"emissions","NetCDF","CO","kg","accumulation",
                           json.dumps(cfg))


def proposal(scan,selection,mode="native", extra=None):
    brief = service.planning_summary(scan,selection,mode,"NetCDF")
    task, = extend_plan(brief,scan,selection,variable="CO")["field_workflow_tasks"]
    sources = {f["variable"]:f["field_id"] for f in task["field_workflow_protocol"]["sources"]}
    data = {"task":task["id"],"graph":{"nodes":[{"id":"step","algorithm":SPATIAL,
                                                "parents":[sources["CO"]],"parameters":{}}],"output":"step"},
            "resource_bindings":{"target_grid":sources.get("cells",sources["CO"])}}
    data.update(extra or {})
    return field_workflow_option(data,task)


def test_native_workflow_is_scoped_to_verified_configuration_and_files(tmp_path):
    scan,selected,cfg = example(tmp_path)
    with pytest.raises(ValueError,match="locally confirmed"):
        proposal(scan,selected,extra={"model_preprocessing":True, "approval":"invented"})
    prepare(scan,selected,cfg)
    row = proposal(scan,selected)
    assert resolve_model_preprocessing(scan,row) == {"model_preprocessing":True}
    assert "ratios" not in row
    with pytest.raises(ValueError,match="locally confirmed"):
        proposal(scan,selected,mode="convert")
    current = dict(row,model_preprocessing_approval="wrong")
    with pytest.raises(ValueError,match="changed"):
        resolve_model_preprocessing(scan,current)
    forged = dict(row,scope={"variable":"cells"})
    with pytest.raises(ValueError,match="variable"):
        resolve_model_preprocessing(scan,forged)
    root = next(f["field_id"] for f in row["field_bindings"] if f["variable"] == "CO")
    with pytest.raises(ValueError, match="selected target"):
        resolve_model_preprocessing(scan,dict(row,resource_bindings={"target_grid":root}))
    scan.pop("_model_preprocessing_permission")
    with pytest.raises(ValueError,match="locally confirmed"):
        resolve_model_preprocessing(scan,row)


def test_native_time_allocation_requires_a_verified_day_and_local_fractions(tmp_path):
    scan,selected,cfg = example(tmp_path)
    cfg["field_workflow"].update(operations=[TEMPORAL],time_basis="UTC",daily_total_date="2014-01-02")
    with pytest.raises(ValueError,match="accumulation period"):
        prepare(scan,selected,cfg)
    cfg["field_workflow"]["daily_total_date"]="2014-01-01"
    with pytest.raises(ValueError,match="24 finite"):
        prepare(scan,selected,cfg)
    cfg["field_workflow"]["ratios"]=[1/24]*24
    prepare(scan,selected,cfg)
    with pytest.raises(ValueError, match="locally confirmed"):
        proposal(scan,selected)


def test_allocation_uses_actual_cf_bounds_and_rejects_conflicting_metadata(tmp_path):
    from ecodata.desktop.workflow_authority import confirm_model_preprocessing
    scan,selected,cfg = example(tmp_path)
    cfg["field_workflow"].update(operations=[TEMPORAL],daily_total_date="2014-01-01",
                                 time_basis="UTC",ratios=[1/24]*24)
    with xr.open_dataset(tmp_path/"a.nc") as raw:
        ds = raw.load()
    del ds.CO.attrs["daily_total_date"]
    ds = ds.assign_coords(time=np.datetime64("2014-01-01T00:00:00"))
    ds.time.attrs["bounds"] = "support"
    ds["support"] = ("bnds",np.array(["2014-01-01","2014-01-02"],dtype="datetime64[ns]"))
    confirm_model_preprocessing(scan,selected,{"id":"cmaq"},cfg,ds,"CO")
    ds.CO.attrs["daily_total_date"] = "2014-01-01"
    ds["support"] = ("bnds",np.array(["2014-01-01","2014-01-03"],dtype="datetime64[ns]"))
    with pytest.raises(ValueError,match="accumulation period"):
        confirm_model_preprocessing(scan,selected,{"id":"cmaq"},cfg,ds,"CO")
