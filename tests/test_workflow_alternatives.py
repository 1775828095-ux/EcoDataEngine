from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.workflow_alternatives import include_training_resources, replace_protected_resources
from ecodata.io.structures import table_dataset


def test_unused_approved_observations_drive_real_interpolation(tmp_path):
    inputs = Path(__file__).resolve().parents[1] / "examples" / "cmaq_case" / "input"
    with xr.open_dataset(inputs / "pm25_background.nc") as data:
        grid = data[["PM25"]].isel(time=0).load().assign_attrs(source_id="aqmd-grid")
    stations = pd.read_csv(inputs / "pm25_station.csv")
    current = pd.to_datetime(stations.time).eq(pd.Timestamp(grid.time.item()))
    stations["split"] = np.where(current, "train", "holdout")
    stations["variable"] = "PM25"
    obs = table_dataset(stations.rename(columns={"PM25": "value"}), crs="EPSG:4326")
    obs.attrs.update(ecodata_resource_for="aqmd-grid", ecodata_resource_variable="PM25",
                     ecodata_resource_role="observations", ecodata_resource_provenance="measured", split="train")
    def write(name, ds, variable):
        path = tmp_path / name
        ds.to_netcdf(path)
        return dict(name=name, format="NetCDF", bytes=path.stat().st_size,
                    ref=(path, None, None, None), fields=[dict(name=variable)], metadata=dict(ds.attrs))
    rows = [write("model.nc", grid, "PM25"),
            write("held.nc", obs.assign_attrs(split="holdout"), "value"),
            write("available.nc", obs, "value")]
    scan = dict(rows=rows)
    approved = {f"D{i}.F1": {"variable_name": row["fields"][0]["name"]} for i, row in enumerate(rows, 1)}
    protocol = make_field_workflow_protocol(scan, {"fields": ["D1.F1", "D2.F1"]}, {}, approved)
    include_training_resources(scan, protocol, approved)
    task = dict(id="test", field_workflow_protocol=protocol)
    node = dict(id="idw", algorithm="fusion.idw", parents=["source:0"], parameters={})
    entry = dict(graph=dict(nodes=[node], output="idw"), resource_bindings={"observations": "D2.F1"})
    row = field_workflow_option(entry, task)
    changes = replace_protected_resources(scan, row)
    assert changes == [dict(role="observations", original_field="D2.F1", training_field="D3.F1")]
    assert protocol["sources"][1]["protected"]
    _, _, report = execute(scan, row, full=True)
    assert report["quality"] == "QUALITY_ACCEPTED"
    assert report["resources"]["observations"]["field_id"] == "D3.F1"
    assert report["resources"]["observations"]["records"] == int(current.sum())
    forbidden = deepcopy(entry)
    forbidden["graph"]["nodes"][0]["parents"] = ["D3.F1"]
    with pytest.raises(ValueError, match="supporting|training fields"):
        field_workflow_option(forbidden, task)


@pytest.mark.parametrize("changed", ["unapproved", "holdout", "other_application", "unknown_provenance"])
def test_only_identified_approved_training_sources_are_offered(changed):
    field = dict(name="temperature")
    meta = dict(ecodata_resource_for="model-1", ecodata_resource_variable="temperature",
                ecodata_resource_role="training_reference", ecodata_resource_provenance="measured", split="train")
    if changed == "holdout":
        meta["split"] = "final_test"
    if changed == "other_application":
        meta["ecodata_resource_for"] = "other"
    if changed == "unknown_provenance":
        meta.pop("ecodata_resource_provenance")
    scan = dict(rows=[dict(fields=[field], metadata=dict(source_id="model-1")), dict(fields=[field], metadata=meta)])
    approved = {"D1.F1": {}, "D2.F1": {}}
    if changed == "unapproved":
        del approved["D2.F1"]
    protocol = make_field_workflow_protocol(scan, {"fields": ["D1.F1"]}, {}, approved)
    include_training_resources(scan, protocol, approved)
    assert [item["field_id"] for item in protocol["sources"]] == ["D1.F1"]
