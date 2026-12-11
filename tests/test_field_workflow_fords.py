"""End-to-end field recommendations on real WRF meteorology and USGS terrain when available."""
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop import recommendations
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs


DATA = Path(os.environ.get("ECODATA_FORDS_INPUTS", Path(__file__).resolve().parents[2] / "outputs" / "fords-real"))
CASES = {
    "terrain.fords_temperature": ("coarse.nc", "air_temperature", {
        "source_elevation": ("coarse.nc", "elevation_coarse"), "target_elevation": ("target.nc", "elevation")}),
    "terrain.fords_pressure": ("pressure.nc", "surface_air_pressure", {
        "source_elevation": ("aux_pressure.nc", "elevation_reference"), "target_elevation": ("aux_pressure.nc", "elevation"),
        "target_air_temperature": ("aux_pressure.nc", "temperature"), "reference_air_temperature": ("aux_pressure.nc", "temperature_reference")}),
}


def checked_task(folder, algorithm, *, bind_roles=True):
    scan, _ = Scanner().scan(folder)
    fields = {(row["name"], field["name"]):f"D{i}.F{j}" for i,row in enumerate(scan["rows"],1)
              for j,field in enumerate(row["fields"],1) if not field.get("axis")}
    primary, variable, roles = CASES[algorithm]
    permitted = [fields[(primary, variable)], *(fields[ref] for ref in roles.values())]
    context = dict(fields=permitted)
    protocol = recommendations.make_field_workflow_protocol(scan, context, {}, {})
    assert set(roles) <= set(protocol["resource_roles"]) and protocol["binding_status"] == "bound"
    task = dict(id="case:conversion", candidate="case", operation="conversion", context=context,
                allowed_recipes=[], field_workflow_protocol=protocol)
    offer = dict(task=task["id"], recipe="field_workflow", graph=dict(
        nodes=[dict(id="adjust", algorithm=algorithm, parents=[permitted[0]], parameters={})], output="adjust"),
        resource_bindings={role: fields[ref] for role,ref in roles.items()} if bind_roles else {})
    row, = recommendations.validate(dict(recommendations=[offer]), dict(tasks=[task]))
    assert row.get("field_workflow") and row["advisory_only"], row
    return scan, row


def real_inputs(folder, algorithm):
    primary, _, roles = CASES[algorithm]
    files = {primary, *(name for name,_ in roles.values())}
    if not all((DATA / name).is_file() for name in files):
        pytest.skip("Prepared WRF REAL_EM and USGS 3DEP fields are not installed")
    for file in files:
        shutil.copyfile(DATA / file,folder / file)


@pytest.mark.parametrize("algorithm", list(CASES))
def test_real_fords_field_recommendation_and_full_export(tmp_path,algorithm):
    real_inputs(tmp_path, algorithm)
    if platform_registry().get(algorithm).spec.status != "available":
        pytest.skip("Verified pinned ForDs and its execution dependencies are unavailable")
    scan, row = checked_task(tmp_path,algorithm,bind_roles=algorithm.endswith("pressure"))
    verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    sample = row["field_trials"][-1]
    assert sample["quality"] == "QUALITY_ACCEPTED"
    selected = selected_result(scan,row)
    report = selected["original_report"][0]
    assert report["quality"] == "QUALITY_ACCEPTED" and report["output_read_back"]
    primary, variable, roles = CASES[algorithm]
    assert set(roles).issubset(report["resources"])
    content = selected["files"][0][1]
    with xr.open_dataset(io.BytesIO(content)) as ds, xr.open_dataset(tmp_path / primary) as original:
        field = ds[variable]
        assert field.dims == ("time","lat","lon") and field.shape == (original.sizes["time"],12,12)
        np.testing.assert_array_equal(field.time.values,original.time.values)
        assert np.isfinite(field.values).all() and (field.values > 0).all()
        if algorithm.endswith("temperature"):
            with xr.open_dataset(tmp_path / "target.nc") as target:
                np.testing.assert_array_equal(field.lat,target.lat)
                np.testing.assert_array_equal(field.lon,target.lon)
                np.testing.assert_allclose(ds.elevation,target.elevation)
            baseline = original[variable].interp(lat=field.lat,lon=field.lon)
            np.testing.assert_allclose(ds.without_terrain,baseline)
            change = np.max(abs(field - baseline)).item()
            assert field.attrs["units"] == "K" and change > 0
        else:
            with xr.open_dataset(tmp_path / "aux_pressure.nc") as aux:
                # Independent cell-by-cell evaluation of the pinned upstream hydrostatic relation.
                dz = aux.elevation - aux.elevation_reference
                mean_air = (aux.temperature + aux.temperature_reference) * 0.5
                expected = original[variable] * np.exp(-9.81 * dz / (287. * mean_air))
                np.testing.assert_allclose(field,expected.transpose(*field.dims),rtol=1e-10,atol=1e-7)
                delta = field - original[variable]
                nonzero = abs(dz) > 1.
                assert float(nonzero.sum()) > 0 and bool((delta.where(nonzero)*dz).max(skipna=True)<0)
            np.testing.assert_array_equal(field.lat,original.lat)
            np.testing.assert_array_equal(field.lon,original.lon)
            change = np.max(abs(delta)).item()
            assert field.attrs["units"] == "Pa" and change > 0
        assert ds.attrs["algorithm_id"] == algorithm
        bounds = [float(field.min()),float(field.max())]
    output = os.environ.get("ECODATA_FORDS_EVIDENCE")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True,exist_ok=True)
        path = folder / (algorithm+".nc")
        path.write_bytes(content)
        evidence=dict(algorithm=algorithm, test="local recommendation validation → development trial → selection → whole fields",
            recommended_graph=row["graph"], development=sample, selected=report, min_max=bounds,
            maximum_terrain_change=change, sha256=hashlib.sha256(content).hexdigest(), source_manifest=str(DATA/"input_manifest.json"),
            path=path.name, independently_measured_accuracy=False)
        (folder/(algorithm+".json")).write_text(json.dumps(evidence,ensure_ascii=False,indent=2,default=str),encoding="utf8")


@pytest.mark.parametrize("defect", ["wrong_quantity","missing_time","wrong_crs","held_resource","role_alias",
                                   "wrong_application","time_basis","vertical_datum"])
def test_pressure_rejects_invalid_auxiliary_field(tmp_path,defect):
    # Deliberately small constructed data for negative controls. No observational skill is claimed.
    coords=dict(lat=[33.,34.,35.,36.],lon=[-119.,-118.,-117.,-116.],time=[np.datetime64("2008-02-05T12:00")])
    attrs=dict(crs="EPSG:4326",source_id="control",time_basis="UTC")
    values=np.ones((1,4,4))
    pressure=xr.Dataset({"surface_air_pressure":(("time","lat","lon"),values*100000,dict(standard_name="surface_air_pressure",units="Pa"))},
                        coords=coords,attrs=attrs)
    pressure.to_netcdf(tmp_path/"pressure.nc")
    aux = xr.Dataset(coords=coords,attrs=dict(attrs))
    for role,(filename,field) in CASES["terrain.fords_pressure"][2].items():
        elev = role.endswith("elevation")
        aux[field] = (("lat","lon"),values[0]*100.) if elev else (("time","lat","lon"),values*288.)
        aux[field].attrs.update(workflow_resource_role=role,standard_name="surface_altitude" if elev else "air_temperature",
                                units="m" if elev else "K")
    if defect=="wrong_quantity":
        aux.temperature.attrs.update(standard_name="sea_surface_temperature")
    if defect=="missing_time":
        aux = aux.assign_coords(time=[np.datetime64("2008-02-06T12:00")])
    if defect=="wrong_crs":
        aux.attrs.update(crs="EPSG:3857")
    if defect=="held_resource":
        aux.temperature.attrs.update(split="holdout")
    if defect=="role_alias":
        aux.temperature.attrs.update(workflow_resource_role="reference_air_temperature")
    if defect=="wrong_application":
        aux.attrs.update(ecodata_resource_for="another-model")
    if defect=="time_basis":
        aux.attrs.update(time_basis="local standard time")
    if defect=="vertical_datum":
        aux.elevation.attrs.update(vertical_datum="NAVD88")
        aux.elevation_reference.attrs.update(vertical_datum="ellipsoid")
    aux.to_netcdf(tmp_path/"aux_pressure.nc")
    if platform_registry().get("terrain.fords_pressure").spec.status != "available":
        # Binding checks are independent of installation; use the same real contract graph.
        scan, _ = Scanner().scan(tmp_path)
        ids = {(r["name"], f["name"]): (f"D{i}.F{j}", f["name"]) for i,r in enumerate(scan["rows"],1) for j,f in enumerate(r["fields"],1)}
        primary,variable,roles = CASES["terrain.fords_pressure"]
        fields = [ids[(primary,variable)],*(ids[ref] for ref in roles.values())]
        row = dict(field_bindings=[dict(id=f"source:{i}",field_id=fid,variable=v) for i,(fid,v) in enumerate(fields)],
                   resource_bindings={role: ids[ref][0] for role,ref in roles.items()},
                   graph=dict(nodes=[dict(id="apply",algorithm="terrain.fords_pressure",parents=["source:0"],parameters={})],output="apply"))
    else:
        scan,row=checked_task(tmp_path,"terrain.fords_pressure")
    expected = dict(wrong_quantity="air_temperature",missing_time="exact source coordinates",wrong_crs="geographic CRS",
                    held_resource="reserved",role_alias="conflicts with declared resource role",
                    wrong_application="different application source",time_basis="different time basis",
                    vertical_datum="different vertical datums")[defect]
    with pytest.raises(ValueError,match=expected), ExitStack() as stack:
        bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,resources=row["resource_bindings"],
                             full=True,registry=platform_registry())
