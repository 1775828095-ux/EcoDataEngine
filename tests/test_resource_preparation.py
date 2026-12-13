import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import SearchInput, make_context, parse_inputs, platform_registry
from ecodata.algorithms.raster_reconstruction_task import degradation
from ecodata.algorithms.registered_graph import execute_field_graph, proposal_request
from ecodata.io.structures import table_dataset


def single(operation):
    return dict(nodes=[dict(id="run",algorithm=operation,parents=["source:0"])],output="run")


def series(times, values, *, daily=True, source="model-A", entity="station-A"):
    dims = ("time","lat","lon") if daily else ("time",)
    values = np.asarray(values,float)
    coords = {"time":times}
    if daily:
        coords.update(lat=[32.],lon=[110.])
        values = values[:,None,None]
    attrs = dict(units="mm/day" if daily else "K", data_kind="continuous", spatial_semantics="point",
                 temporal_semantics="accumulation" if daily else "instantaneous",
                 physical_variable="precipitation_amount" if daily else "air_temperature")
    if daily:
        attrs["interval_seconds"] = 86400
    dataset = xr.Dataset({"v":(dims,values,attrs)},coords=coords,
                         attrs=dict(entity_id=entity,source_id=source,time_basis="UTC"))
    if daily:
        dataset.attrs["crs"] = "EPSG:4326"
    return dataset


def temporal_request(unit):
    return dict(task="temporal",variable="v",unit=unit,semantic_type="continuous",allow_training=True,nonnegative=True)


def test_tagged_history_is_bound_and_used_for_daily_month_mean():
    prior_time = pd.date_range("2020-01-01","2020-12-31")
    prior = series(prior_time,prior_time.month.to_numpy(),source="observed-A")
    prior.attrs.update(split="train",ecodata_resource_role="training_reference")
    dates = pd.date_range("2021-02-01",periods=3)
    application = series(dates,[7,np.nan,9])
    inputs = [SearchInput("current.nc","primary",application.to_netcdf()),
              SearchInput("prior.nc","auxiliary",prior.to_netcdf())]
    parsed,audit = parse_inputs(inputs)
    request = temporal_request("mm/day")
    assert audit[1]["role"] == "training_reference"
    context,_,_ = make_context(parsed,request)
    registry = platform_registry()
    info = proposal_request(registry,context,request)["resources"]["preparation"]
    assert info["fitted_state"]["status"] == "DERIVED"
    assert info["fitted_state"]["records"] == len(prior_time)
    assert "affine_intercept" not in context.parameters["fitted_state"]
    output,trace = execute_field_graph(single("reconstruction.daily_month_mean"),registry,context)
    np.testing.assert_array_equal(output.v.values.ravel(),[7,2,9])
    np.testing.assert_array_equal(output.time,dates)
    assert any(edge["to"].endswith(".state") for node in trace for edge in node["edges"])

    unavailable,_,_ = make_context(parsed,{**request,"allow_training":False})
    assert "fitted_state" not in unavailable.parameters
    holdout = prior.assign_attrs(split="test")
    blocked,_,_ = make_context([("primary",application),("training_reference",holdout)],request)
    assert "fitted_state" not in blocked.parameters
    assert blocked.parameters["resource_preparation"]["prior"]["status"] == "BLOCKED"


def test_prior_pair_derives_only_same_source_coefficients():
    clock = pd.date_range("2020-01-01","2020-12-31")
    observed = series(clock,np.full(len(clock),4),source="observations-A").assign_attrs(split="train")
    old = series(clock,np.full(len(clock),3)).assign_attrs(split="train")
    application = series(pd.date_range("2021-01-01",periods=3),[6,7,8])
    request = temporal_request("mm/day")
    parsed = [("primary",application),("training_reference",observed),("historical_simulation",old)]
    context,_,_ = make_context(parsed,request)
    output,_ = execute_field_graph(single("bias.prior_series_affine"),platform_registry(),context)
    np.testing.assert_allclose(output.v.values.ravel(),[7,8,9])
    invalid,_,_ = make_context([*parsed[:2],("historical_simulation",old.assign_attrs(source_id="model-B"))],request)
    assert "fitted_state" not in invalid.parameters
    assert "source_id" in invalid.parameters["resource_preparation"]["fitted_state"]["reason"]


@pytest.mark.parametrize("located", [True, False], ids=["located-station", "unknown-location"])
def test_retained_hourly_observations_build_the_existing_baseline_state(located):
    from ecodata.algorithms.dag import DAGError

    times = pd.date_range("2020-01-01",periods=24*31,freq="h")
    observed = series(times,280+times.hour.to_numpy(),daily=False,source="station-A-gauge").assign_attrs(
        split="train",source_role="measured")
    current = series(pd.date_range("2020-02-01",periods=4,freq="h"),[280,np.nan,282,283],daily=False)
    current.attrs["source_role"] = "simulation"
    if located:
        observed = observed.assign_coords(lat=32., lon=110.).assign_attrs(crs="EPSG:4326")
        current = current.assign_coords(lat=32., lon=110.).assign_attrs(crs="EPSG:4326")
    context,_,_ = make_context([("primary",current),("training_reference",observed)],temporal_request("K"))
    assert context.parameters["resource_preparation"]["entity_history"]["records"] == len(times)
    if not located:
        with pytest.raises(DAGError, match="Station locator lacks declared coordinates"):
            execute_field_graph(single("baseline.temporal_hour_median"), platform_registry(), context)
        return
    for operation in ("baseline.temporal_hour_median","baseline.temporal_calendar_knn"):
        output,_ = execute_field_graph(single(operation),platform_registry(),context)
        assert np.isfinite(output.v).all()
        np.testing.assert_array_equal(output.v.values[[0,2,3]],[280,282,283])
    assert execute_field_graph(single("baseline.temporal_hour_median"),platform_registry(),context)[0].v[1] == 281


def test_explicit_observed_coarse_grid_builds_operator_and_runs_projection():
    fine = xr.Dataset({"v":(("lat","lon"),np.full((6,6),8.),dict(
        units="1",physical_variable="test_intensity",spatial_semantics="cell_mean",data_kind="continuous"))},
        coords=dict(lat=np.arange(6)*.01+32.,lon=np.arange(6)*.01+110.),attrs={"crs":"EPSG:4326"})
    coarse,_ = degradation(fine.assign(v=fine.v+1),3,"v")
    coarse.v.attrs.update(fine.v.attrs)
    target = fine.coords.to_dataset().assign_attrs(crs="EPSG:4326")
    request = dict(task="spatial",variable="v",unit="1",semantic_type="continuous")
    sources = [("primary",fine),("target",target),("coarse_reference",coarse)]
    context,_,_ = make_context(sources,request)
    assert context.parameters["degradation_operator"].shape==(9,36)
    assert context.parameters["coarse_reference"].v.size==9
    output,trace = execute_field_graph(single("raster_task.coarse_consistency"),platform_registry(),context)
    np.testing.assert_allclose(context.parameters["degradation_operator"] @ output.v.values.ravel(),
                               coarse.v.values.ravel(),atol=1e-6)
    assert any(edge["to"].endswith(".resource_coarse_reference") for node in trace for edge in node["edges"])
    outside = coarse.assign_coords(lon=coarse.lon+10)
    blocked,_,_ = make_context([*sources[:2],("coarse_reference",outside)],request)
    assert "degradation_operator" not in blocked.parameters
    assert blocked.parameters["resource_preparation"]["degradation_operator"]["status"] == "BLOCKED"
    with pytest.raises(ValueError,match="could not be derived"):
        make_context([*sources[:2],("coarse_reference",outside)],{**request,"requirements":{"require_coarse_consistency":True}})


def test_uploaded_observation_crs_and_auxiliary_are_retained_without_guessing():
    app = series(pd.date_range("2021-02-01",periods=2),[1,2])
    obs = table_dataset(pd.DataFrame(dict(split=["train"],value=[2.],unit=["mm/day"],
                                          latitude=[32.],longitude=[110.])),crs="EPSG:4326")
    aux = xr.Dataset({"elevation":(("lat","lon"),[[120.]],{"units":"m"})},
                     coords={"lat":[32.],"lon":[110.]},attrs={"crs":"EPSG:4326"})
    context,_,_ = make_context([("primary",app),("observations",obs),("auxiliary",aux)],temporal_request("mm/day"))
    assert context.parameters["observation_crs"]=="EPSG:4326"
    assert context.parameters["resource_preparation"]["observations"]["records"]==1
    assert context.parameters["resource_preparation"]["auxiliaries"]["datasets"]==1
    assert context.auxiliaries[0] is aux


def test_workbench_finds_the_bound_uploaded_resource_without_using_it_as_a_source(tmp_path, monkeypatch):
    from ecodata.algorithms import automatic_preparation, platform_search
    from ecodata.interface.engineering_upload import LocalUpload
    from zipfile import ZipFile

    dates = pd.date_range("2020-01-01","2020-12-31")
    prior = series(dates,dates.month.to_numpy(),source="observed-A")
    prior.attrs.update(split="train",ecodata_resource_role="training_reference",
                       ecodata_resource_for="model-A",ecodata_resource_variable="v")
    active = series(pd.date_range("2021-02-01",periods=3),[7,np.nan,9])
    files = {
        "active.nc": active,
        "prior.nc": prior,
        "unmatched.nc": prior.assign_attrs(ecodata_resource_for="model-B"),
        "held.nc": prior.assign_attrs(split="final_test"),
    }
    uploads = []
    for filename, dataset in files.items():
        path = tmp_path / filename
        dataset.to_netcdf(path)
        uploads.append(LocalUpload(filename,path))

    def local_trial(inputs, request, folder, **_):
        assert [(item.filename,item.role) for item in inputs] == [
            ("active.nc","primary"),("prior.nc","training_reference")]
        context,_,_ = make_context(parse_inputs(inputs)[0],request)
        result,_ = execute_field_graph(single("reconstruction.daily_month_mean"),platform_registry(),context)
        np.testing.assert_array_equal(result.v.values.ravel(),[7,2,9])
        return {"status":"PASS"}

    def main_dispatch(sources, model, folder, progress, **_):
        assert [item.name for item in sources] == ["active.nc"]
        output = platform_search.process_current_input(
            [SearchInput(item.name,"primary",item.getvalue()) for item in sources],
            temporal_request("mm/day"),folder/"trial")
        archive = folder/"product.zip"
        with ZipFile(archive,"w") as saved:
            saved.writestr("result.txt",output["status"])
        return dict(archive=archive,manifest={})

    monkeypatch.setattr(platform_search,"_process_with_stability",local_trial)
    monkeypatch.setattr(automatic_preparation,"_prepare_uploads",main_dispatch)
    monkeypatch.setattr("ecodata.models.final_check.attach_final_check",
                        lambda *args,**kwargs: {"format":{"status":"PASS"},"project":{"status":"NOT_REQUESTED"},
                                               "native":{"status":"NOT_RUN"}})
    result = automatic_preparation.prepare_uploads(uploads,"data_only",tmp_path/"workbench")
    records = {row["file"]:row for row in result["uploaded_algorithm_resources"]}
    assert records["prior.nc"]["status"] == "BOUND" and records["prior.nc"]["sha256"]
    assert records["unmatched.nc"]["status"] == "UNMATCHED"
    assert records["held.nc"]["status"] == "BLOCKED"
    with ZipFile(result["archive"]) as saved:
        assert saved.testzip() is None
        assert "_ecodata/uploaded_algorithm_resources.json" in saved.namelist()


def test_tagged_training_resource_bypasses_auxiliary_recovery(monkeypatch):
    from ecodata.core import recovery

    prior = series(pd.date_range("2020-01-01",periods=3),[1,np.nan,3])
    prior.attrs.update(split="train",ecodata_resource_role="training_reference")
    def forbidden(*args,**kwargs):
        pytest.fail("A retained training observation must not enter auxiliary gap recovery")
    monkeypatch.setattr(recovery,"recover",forbidden)
    original=SearchInput("history.nc","auxiliary",prior.to_netcdf())
    result=recovery.search_inputs([original])[0]
    assert result.role == "training_reference"
    assert result.content == original.content


def test_trial_lineage_uses_actual_prior_clock_and_rejects_forged_cutoff():
    from ecodata.algorithms.task_validation import check_lineage

    current = series(pd.date_range("2021-02-01",periods=3),[7,np.nan,9])
    prior = series(pd.date_range("2020-12-01",periods=3),[1,2,3]).assign_attrs(split="train")
    base = SearchInput("current.nc","primary",current.to_netcdf())
    check_lineage([base,SearchInput("prior.nc","training_reference",prior.to_netcdf())],current,"v")
    overlapping = prior.assign_coords(time=pd.date_range("2021-01-31",periods=3)).assign_attrs(training_end="2020-12-31")
    with pytest.raises(ValueError,match="overlap"):
        check_lineage([base,SearchInput("prior.nc","training_reference",overlapping.to_netcdf())],current,"v")
    with pytest.raises(ValueError,match="explicit, consistent train split"):
        check_lineage([base,SearchInput("holdout.nc","training_reference",prior.assign_attrs(split="test").to_netcdf())],current,"v")
