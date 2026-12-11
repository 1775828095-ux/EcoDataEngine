"""Exercise pinned V5 backend processes on actual task-field data when installed."""
import io
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.expansion_v5 import V5Plugin
from ecodata.desktop import recommendations
from ecodata.desktop.field_workflows import verify, selected_result
from ecodata.desktop.scan import Scanner

ROOT = Path(__file__).resolve().parents[1]


def offer(scan, aid, fields, *, resource_role="target_grid", params=None, task_id="case:conversion", bound=None):
    ids = {row["name"]: (i, {field["name"]: j for j,field in enumerate(row["fields"],1)})
           for i,row in enumerate(scan["rows"],1)}
    checked = [f"D{ids[name][0]}.F{ids[name][1][field]}" for name,field in fields]
    context = {"fields":checked}
    protocol = recommendations.make_field_workflow_protocol(scan,context,bound or {},{})
    task = dict(id=task_id, candidate="case", operation="conversion", context=context,
                allowed_recipes=[], field_workflow_protocol=protocol)
    entry = dict(task=task_id,recipe="field_workflow",graph=dict(nodes=[
        dict(id="run",algorithm=aid,parents=[checked[0]],parameters=params or {})],output="run"),
        resource_bindings={resource_role:checked[1]},reason="Run the requested official numerical backend on the task fields")
    row, = recommendations.validate({"recommendations":[entry]},{"tasks":[task]})
    return row


def run_trial(scan, row):
    assert row.get("field_workflow"), row
    verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    assert row["field_trials"][-1]["quality"] == "QUALITY_ACCEPTED"
    result = selected_result(scan,row)
    report = result["original_report"][0]
    assert report["scope"] == "selected_fields" and report["quality"] == "QUALITY_ACCEPTED"
    with xr.open_dataset(io.BytesIO(result["files"][0][1])) as ds:
        return ds.load(), report


def usgs_resampling_inputs():
    import rasterio
    from pyproj import Transformer
    with rasterio.open(ROOT / "examples/cmaq_case/input/dem.tif") as dem:
        values = dem.read(1,masked=True).filled(np.nan)
        rows, cols = np.indices(values.shape)
        x,y = rasterio.transform.xy(dem.transform,rows,cols)
        lon,lat = Transformer.from_crs(dem.crs,4326,always_xy=True).transform(
            np.array(x).reshape(values.shape),np.array(y).reshape(values.shape))
    source = xr.Dataset({"elevation":(("row","col"),values,dict(units="m",standard_name="surface_altitude"))},
                        coords={"lat":(("row","col"),lat), "lon":(("row","col"),lon)},attrs={"crs":"EPSG:4326"})
    with xr.open_dataset(ROOT / "examples/cmaq_case/input/pm25_background.nc") as ds:
        target = ds[["PM25"]].isel(time=0).load()
    return source, target


@pytest.mark.parametrize("algorithm", ["pyresample_nearest","pyresample_bilinear"])
def test_desktop_v5_dem_recommendation_trial_and_export(tmp_path,algorithm):
    if V5Plugin(algorithm).spec.status != "available":
        pytest.skip("Optional official V5 pyresample worker is not installed")
    source, target = usgs_resampling_inputs()
    source.to_netcdf(tmp_path / "usgs.nc")
    target.to_netcdf(tmp_path / "target.nc")
    scan,_ = Scanner().scan(tmp_path)
    row = offer(scan, "v5."+algorithm,[("usgs.nc","elevation"),("target.nc","PM25")],params=dict(radius_m=5000.))
    product, report = run_trial(scan,row)
    assert product.elevation.shape == (3,3) and np.isfinite(product.elevation).all()
    assert product.elevation.attrs["units"] == "m" and product.attrs["algorithm_id"] == "v5."+algorithm

@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_ape_binds_curvilinear_resampler_on_the_actual_parent(method):
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.core.schemas import EcoDataBundle

    operator = V5Plugin("pyresample_" + method)
    if operator.spec.status != "available":
        pytest.skip("Optional official V5 pyresample worker is not installed")
    source, target = usgs_resampling_inputs()
    source = source.assign_attrs(source_id="USGS swath")
    source.elevation.attrs.update(physical_variable="surface_altitude", data_kind="continuous",
                                  spatial_semantics="grid_estimate")
    target = target.assign_attrs(crs="EPSG:4326")
    settings = dict(radius_m=5000., resampling=method, target_grid=target)
    single = AlgorithmContext((EcoDataBundle(source),), "elevation", "continuous", parameters=settings)
    reference = operator.run(single).data.dataset.assign_attrs(source_id="explicit reference grid")
    reference.elevation.attrs.update(source.elevation.attrs)
    context = AlgorithmContext((EcoDataBundle(reference), EcoDataBundle(source)), "elevation", "continuous",
                               parameters=settings, model_constraints={"unit":"m"})
    graph = dict(nodes=[dict(id="source_unit", algorithm="units.harmonize", parents=["source:1"],
                             parameters={"target_unit":"m"}),
                        dict(id="fuse", algorithm="fusion.primary_weighted_mean", parents=["source:0","source_unit"],
                             parameters={"primary_index":0, "primary_share":0.6})], output="fuse")
    result = UnifiedAlgorithmPipeline(platform_registry()).run_graph(context, graph, auto_bridge=True)
    assert result.report["connection"]["planner"] == "APE"
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]] == [
        "units.harmonize", operator.spec.id, "fusion.primary_weighted_mean"]
    xr.testing.assert_allclose(result.data.dataset.elevation, reference.elevation)


def edgar_case(folder):
    """A representative UTC day derived from an annual mean, without assuming measured hourly rates."""
    import pandas as pd
    from pyproj import Transformer

    path = ROOT / "examples/ai_round1/cmaq/emissions/A_EDGAR_CO_2014_Paris.nc"
    with xr.open_dataset(path) as ds:
        flux = ds.fluxes.values.astype(float)
        assert ds.fluxes.attrs["units"] == "kg m-2 s-1"
        lon = np.r_[ds.lon.values - .05, ds.lon.values[-1] + .05]
        lat = np.r_[ds.lat.values - .05, ds.lat.values[-1] + .05]
    transformer = Transformer.from_crs(4326, 6933, always_xy=True)
    x = transformer.transform(lon, np.zeros_like(lon))[0]
    y = transformer.transform(np.zeros_like(lat), lat)[1]
    uniform = np.linspace(y[0], y[-1], len(y))
    overlap = np.maximum(0., np.minimum(uniform[1:,None], y[None,1:]) - np.maximum(uniform[:-1,None], y[None,:-1]))
    mass = (overlap @ flux) * np.diff(x) * 86400
    np.testing.assert_allclose(mass.sum(), np.sum(flux * np.diff(x) * np.diff(y)[:,None] * 86400))
    def mid(a):
        return (a[1:] + a[:-1]) / 2
    field = dict(units="kg", spatial_semantics="cell_total", variable_role="emissions", temporal_semantics="accumulation",
                 time_basis="UTC", daily_total_date="2014-01-01", physical_variable="CO")
    source = xr.Dataset({"CO": (("y","x"), mass, field)}, coords=dict(y=mid(uniform), x=mid(x)),
                        attrs=dict(crs="EPSG:6933", daily_total_date="2014-01-01", time_basis="UTC",
                                   source="European Commission JRC EDGAR v8.1; 2014 mean flux over a 86400 s representative day"))
    source.to_netcdf(folder/"emission.nc")
    fine_y = np.linspace(uniform[0], uniform[-1], 7)
    fine_x = np.linspace(x[0], x[-1], 7)
    target = xr.Dataset({"cell_area": (("y","x"), np.outer(np.diff(fine_y),np.diff(fine_x)), {"units":"m2"})},
                        coords=dict(y=mid(fine_y),x=mid(fine_x)),attrs=dict(crs="EPSG:6933"))
    target.to_netcdf(folder/"grid.nc")
    hours = pd.date_range("2014-01-01", periods=24, freq="h")
    clock = xr.Dataset({"duration": ("time", np.full(24,3600.), {"units":"s", "long_name":"model interval duration"})},
                       coords={"time":hours}, attrs=dict(crs="EPSG:6933", time_basis="UTC"))
    clock.to_netcdf(folder/"clock.nc")
    return float(mass.sum())


def approved_emissions(tmp_path, operations):
    import json
    from ecodata.desktop import service, manual_workflows
    total = edgar_case(tmp_path)
    scan,_ = Scanner().scan(tmp_path)
    by_name = {row["name"]:i for i,row in enumerate(scan["rows"])}
    selection = [(by_name["emission.nc"],"primary"),(by_name["grid.nc"],"target"),(by_name["clock.nc"],"target")]
    config = {"mode":"gridded_emissions", "field_workflow":dict(
        model_preprocessing=True, variable="CO", operations=operations, daily_total_date="2014-01-01",
        time_basis="UTC", ratios=[1/24]*24)}
    service.prepare(scan, selection, "native", {"id":"cmaq"}, "emissions", "NetCDF", "CO", "kg", "accumulation", json.dumps(config))
    brief = manual_workflows.extend_plan({"stage":"plan","mode":"native","sources":[{} for _ in selection]},
                                        scan,selection,variable="CO")
    task, = brief["field_workflow_tasks"]
    names = {src["variable"]:src["field_id"] for src in task["field_workflow_protocol"]["sources"]}
    return total, scan, task, names


@pytest.mark.parametrize("algorithm,target,role", [
    ("v5.emiproc_spatial","cell_area","target_grid"), ("v5.emiproc_temporal","duration","target_time")])
def test_desktop_authorized_edgar_recommendation_trial_and_export(tmp_path,algorithm,target,role):
    if V5Plugin(algorithm.split(".")[1]).spec.status != "available":
        pytest.skip("Optional official V5 emiproc worker is not installed")
    from ecodata.desktop import manual_workflows
    total, scan, task, names = approved_emissions(tmp_path, [algorithm])
    entry = dict(task=task["id"],graph=dict(nodes=[dict(id="allocate",algorithm=algorithm,
                 parents=[names["CO"]],parameters={})],output="allocate"),
                 resource_bindings={role:names[target]},reason="Run the authorized CO inventory preparation")
    reply = manual_workflows.decode([entry],[task])
    assert not reply["field_workflow_rejections"], reply
    product, _ = run_trial(scan,reply["field_workflows"][0])
    assert product.CO.attrs["units"] == "kg" and np.isfinite(product.CO.values).all()
    assert abs(float(product.CO.sum())-total)/total < 1e-8
    if role == "target_grid":
        assert product.CO.shape == (6,6)
    else:
        assert product.CO.shape == (24,3,3) and product.CO.attrs["temporal_semantics"] == "accumulation"

def test_authorized_spatial_then_temporal_preserves_order_and_cell_total(tmp_path):
    if V5Plugin("emiproc_spatial").spec.status != "available":
        pytest.skip("Optional official V5 emiproc worker is not installed")
    from ecodata.desktop import manual_workflows
    first, second = "v5.emiproc_spatial", "v5.emiproc_temporal"
    total, scan, task, names = approved_emissions(tmp_path, [first, second])
    entry = dict(task=task["id"], graph=dict(nodes=[
        dict(id="remap", algorithm=first, parents=[names["CO"]], parameters={}),
        dict(id="allocate", algorithm=second, parents=["remap"], parameters={})],output="allocate"),
        resource_bindings=dict(target_grid=names["cell_area"], target_time=names["duration"]))
    reply = manual_workflows.decode([entry],[task])
    assert not reply["field_workflow_rejections"],reply
    product, report = run_trial(scan, reply["field_workflows"][0])
    assert product.CO.shape == (24,6,6) and abs(float(product.CO.sum())-total)/total < 1e-8
    nodes = report["executed_graph"]["nodes"]
    assert [n["algorithm"] for n in nodes] == [first,second] and nodes[-1]["parents"] == [nodes[0]["id"]]
