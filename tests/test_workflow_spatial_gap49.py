"""Executable coverage for spatial-scope rows from the 49-direction audit."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset


REG = platform_registry()
FINE = (.25, .75, 1.25, 1.75)
COARSE = (.5, 1.5)
TIME = np.datetime64("2023-01-01T10:00:00", "ns")
METADATA = dict(data_kind="continuous", units="1", physical_variable="x", spatial_semantics="cell_mean",
                temporal_semantics="instantaneous")


def grid(axes=COARSE, support="cell_mean", shift=0):
    size = len(axes)
    return xr.Dataset({"x": (("lat", "lon"), np.arange(size*size, dtype=float).reshape(size, size)+shift,
                            dict(METADATA, spatial_semantics=support))},
                     coords={"lat": list(axes), "lon": list(axes)}, attrs={"crs": "EPSG:4326"})


def ctx(ds, target=FINE, **opts):
    return AlgorithmContext((EcoDataBundle(ds),), "x", "continuous", tuple(target), tuple(target),
                            model_constraints={"unit": "1"}, **opts)


def consume(context, result, **changes):
    return replace(context, sources=(result.data,), **changes)


def time_stamp(ds, stamp=TIME):
    ds = ds.assign_coords(time=xr.DataArray(stamp, attrs={"timezone":"UTC"}))
    return ds.assign_attrs(time_basis="UTC")


def add_bounds(ds, coords, boundaries):
    for axis in ("lat", "lon"):
        name = axis + "_bounds"
        ds[name] = ((axis, "bnds"), np.column_stack([boundaries[:-1], boundaries[1:]]))
        ds[axis].attrs["bounds"] = name
    return ds


def stations(points, *, prefix="k", time=TIME):
    return pd.DataFrame([dict(station_id=f"{prefix}{i}", latitude=y, longitude=x, value=1+x*2+y+y*y,
                             split="train", qc_flag="VALID", variable="x", unit="1", time=time,
                             z=[100.,200.,50.,250.,160.,75.][i])
                         for i,(y,x) in enumerate(points)]).assign(
        time=lambda frame: pd.to_datetime(frame.time, utc=True))


KRIGE_POINTS = ((.1,.1),(.1,1.9),(1.9,.1),(1.9,1.9),(.3,1.4),(1.3,.3))
CAL_POINTS = ((.52,.63),(.61,1.39),(1.4,.55),(1.43,1.37))
STATION_OPTS = {"observation_crs": "EPSG:4326", "observation_time_basis": "UTC"}


def test_27_idw_centres_are_not_area_and_true_native_area_can_use_independent_coarse_constraints():
    case = ctx(time_stamp(grid(shift=2)))
    ida, projected = (REG.get(key) for key in ("raster_task.fusion.idw","raster_task.coarse_consistency"))
    estimates = ida.run(case)
    io = estimates.data.dataset
    assert io.time.item() == case.sources[0].dataset.time.item()
    # Declared coarse boundaries intentionally differ from midpoint-derived ones.
    # Full real target cover is still available; each true coarse row must sum to 1.
    actual = add_bounds(time_stamp(grid(shift=5)), COARSE, [0., .9, 2.])
    estimate_input = consume(case, estimates, parameters={"coarse_reference": actual})
    assert io.x.attrs["spatial_semantics"] == "grid_estimate"
    assert "same declared physical variable, unit and pixel support" in projected.compatibility(estimate_input).reasons[0]
    with pytest.raises(ValueError, match="same declared physical variable, unit and pixel support"):
        UnifiedAlgorithmPipeline(REG).compose(replace(case, parameters={"coarse_reference": actual}),
            ["raster_task.fusion.idw", "raster_task.coarse_consistency"])

    # Independently supplied true fine support, not relabeling or substituting the IDW estimate.
    area_prior = add_bounds(time_stamp(grid(FINE, shift=2)), FINE, [0., .5, 1., 1.5, 2.])
    local = replace(ctx(area_prior), parameters={"coarse_reference": actual})
    assert projected.compatibility(local).eligible
    answer = projected.run(local)
    assert float(np.max(abs(answer.data.dataset.x - area_prior.x))) > .5
    assert answer.report["coarse_max_abs_error"] < 1e-5
    axes = np.arange(5)/2
    lat, lon = overlap_weights(axes,[0,.9,2], True), overlap_weights(axes,[0,.9,2])
    np.testing.assert_allclose(lat @ answer.data.dataset.x.values @ lon.toarray().T, actual.x.values, atol=1e-5)
    different_prior = area_prior.copy(deep=True)
    different_prior.x.values[1,1] += .5
    alternate = projected.run(replace(local,sources=(EcoDataBundle(different_prior),))).data.dataset.x.values
    assert not np.allclose(alternate, answer.data.dataset.x)
    partial = add_bounds(time_stamp(grid(shift=5)), COARSE, [-.25,.9,2.])
    reason = projected.compatibility(replace(local, parameters={"coarse_reference": partial})).reasons
    assert "Incomplete latitude coverage" in reason[0]
    missing = projected.compatibility(replace(local, parameters={})).reasons
    assert "Missing actual coarse observation" in missing[0]
    held = actual.assign_attrs(split="acceptance")
    assert "Locked scoring observations" in projected.compatibility(replace(local,parameters={"coarse_reference":held})).reasons[0]
    assert "genuinely coarser" in projected.compatibility(replace(local,parameters={"coarse_reference":io})).reasons[0]
    wrong = actual.copy(deep=True)
    wrong.x.attrs["physical_variable"] = "different"
    assert not projected.compatibility(replace(local,parameters={"coarse_reference":wrong})).eligible
    wrong_time = time_stamp(actual,TIME+np.timedelta64(1,"h"))
    assert not projected.compatibility(replace(local,parameters={"coarse_reference":wrong_time})).eligible
    composed = UnifiedAlgorithmPipeline(REG).compose(local, ["raster_task.coarse_consistency"])
    xr.testing.assert_equal(composed.data.dataset.x,answer.data.dataset.x)


def test_37_nonnegative_to_conservative_runs_on_real_area_but_not_point_estimates():
    projection, remap = (REG.get(key) for key in ("raster_task.nonnegative","spatial.regrid.conservative"))
    for support in ("cell_mean", "point_estimate"):
        raw = ctx(grid(FINE,support,shift=-2), FINE)
        upstream = projection.run(raw)
        assert upstream.data.dataset.x.attrs["spatial_semantics"] == support
        target = consume(raw, upstream, target_lat=COARSE, target_lon=COARSE)
        if support == "cell_mean":
            assert remap.compatibility(target).eligible
            assert np.isfinite(remap.run(target).data.dataset.x).all()
        else:
            assert "cell_mean or flux" in "; ".join(remap.compatibility(target).reasons)


def test_39_actual_station_prior_result_is_not_a_2d_grid():
    ds = xr.Dataset({"x": ("time",[1.,2.,3.],dict(METADATA,spatial_semantics="point"))},
                    coords={"time": pd.date_range("2023-01-01",periods=3), "lat": .6,"lon": .6},
                    attrs={"source_id":"s1","crs":"EPSG:4326"})
    prior = xr.Dataset({"mean_ratio":1.4},attrs={"training_end":"2022-01-01","calibration_source_id":"s1"})
    context = ctx(ds, parameters={"fitted_state":prior})
    upstream = REG.get("bias.prior_series_ratio").run(context)
    np.testing.assert_allclose(upstream.data.dataset.x, [1.4,2.8,4.2])
    check = REG.get("spatial.xarray_min").compatibility(consume(context,upstream))
    assert not check.eligible
    assert "two-dimensional rectilinear grid" in "; ".join(check.reasons)


def test_40_actual_station_grid_result_does_not_recreate_the_parent_grid():
    from test_station_grid_fusion import fixture
    context,truth = fixture(rectilinear=True)
    upstream = REG.get("fusion.station_grid_affine").run(context)
    np.testing.assert_allclose(upstream.data.dataset.precipitation,truth.precipitation)
    check = REG.get("spatial.xarray_max").compatibility(consume(context,upstream,target_lat=FINE,target_lon=FINE))
    assert not check.eligible
    assert "two-dimensional rectilinear grid" in "; ".join(check.reasons)


def test_87_actual_kriging_epoch_and_separate_measured_calibration():
    source = grid(COARSE,support="point_estimate")
    train = stations(KRIGE_POINTS)
    native = ctx(source, target=COARSE, observations=train, parameters=STATION_OPTS)
    ka, fit = (REG.get(key) for key in ("station.pykrige_ordinary","bias.station_affine"))
    background = ka.run(native)
    assert background.data.dataset.time.dims == ()
    assert background.data.dataset.time.values == TIME
    calibration = stations(CAL_POINTS,prefix="c",time=TIME)
    location = dict(lat=xr.DataArray(calibration.latitude,dims="station"),
                    lon=xr.DataArray(calibration.longitude,dims="station"))
    cal_values = background.data.dataset.x.interp(location).values
    calibration["value"] = 1.25*cal_values+.3
    calibration["time"] = calibration.time.dt.tz_localize(None)
    named = table_dataset(calibration,crs="EPSG:4326").assign_attrs(
        source_role="measured",time_basis="UTC",temporal_semantics="instantaneous")
    with_cohort = consume(native,background,parameters=dict(STATION_OPTS,calibration_observations=named))
    assert fit.compatibility(with_cohort).eligible
    out = fit.run(with_cohort)
    assert out.report["scoped_calibration_observations"]
    assert out.report["slope"] == pytest.approx(1.25)
    assert out.report["intercept"] == pytest.approx(.3)
    assert out.data.dataset.time.values == TIME
    graph_result = UnifiedAlgorithmPipeline(REG).compose(replace(native,parameters=with_cohort.parameters),
        ["station.pykrige_ordinary", "bias.station_affine"])
    xr.testing.assert_equal(graph_result.data.dataset.x, out.data.dataset.x)
    assert "overlap" in "; ".join(fit.compatibility(consume(native,background)).reasons)
    undated = ka.run(replace(native,observations=train.assign(time=train.time.dt.tz_localize(None)),
                              parameters={"observation_crs": "EPSG:4326"}))
    assert "time" not in undated.data.dataset.coords
    wrong = named.assign(time=named.time+np.timedelta64(1,"h"))
    assert not fit.compatibility(consume(native,background,parameters=dict(STATION_OPTS,calibration_observations=wrong))).eligible


def test_93_actual_3d_kriging_rejected_before_qp_and_real_2d_grid_solves():
    primary = grid(COARSE,shift=2)
    train = stations(KRIGE_POINTS)
    three = ctx(primary, target=COARSE, observations=train, parameters=dict(STATION_OPTS,target_z=[100.,200.],vertical_unit="m"))
    krige = REG.get("station.pykrige_ordinary3d")
    qpoint = REG.get("downscale.qp")
    actual = krige.run(three)
    assert actual.data.dataset.x.dims == ("z","lat","lon")
    incoming = consume(three,actual,target_lat=FINE,target_lon=FINE)
    check = qpoint.compatibility(incoming)
    assert not check.eligible
    assert "vertical layers need an explicitly selected physical level" in "; ".join(check.reasons)
    one_layer = actual.data.dataset.sel(z=100.)
    manual = replace(incoming,sources=(EcoDataBundle(one_layer),))
    assert "same explicit physical level" in "; ".join(qpoint.compatibility(manual).reasons)
    good = ctx(time_stamp(primary), observations=train, parameters=STATION_OPTS)
    assert qpoint.compatibility(good).eligible
    answer = qpoint.run(good)
    assert answer.data.dataset.time.values == TIME
    np.testing.assert_allclose(answer.data.dataset.x.values.reshape(2,2,2,2).mean(axis=(1,3)), primary.x,atol=1e-5)
    assert "footprint" in "; ".join(qpoint.compatibility(replace(good,target_lat=tuple(np.asarray(FINE)+.3))).reasons)
    twice = replace(good,observations=pd.concat([train,train.iloc[[0]]]))
    assert "unique valid station" in "; ".join(qpoint.compatibility(twice).reasons)


def test_96_actual_exact_time_selection_feeds_metpy_preserving_epoch_and_bounds():
    a = grid(COARSE, shift=2)
    times = pd.date_range(str(TIME),periods=2,freq="1h")
    raw = xr.concat([a,a.assign(x=(a.x+2).assign_attrs(METADATA))],dim=xr.IndexVariable("time",times))
    raw.attrs["time_basis"] = "UTC"
    raw.time.attrs = {"timezone":"UTC","bounds":"time_bounds"}
    raw["time_bounds"] = (("time","bnds"), np.column_stack([times.values,(times+pd.Timedelta(minutes=15)).values]))
    target=(.55,1.,1.45)
    context = ctx(raw,target=target,parameters={"timestamps":[str(times[1])]})
    selector, metpy = (REG.get(key) for key in ("bridge.select_time","raster_task.station.metpy_linear"))
    selected = selector.run(context)
    assert selected.data.dataset.x.sizes["time"] == 1
    assert not metpy.compatibility(context).eligible
    incoming = consume(context,selected)
    assert metpy.compatibility(incoming).eligible
    result = metpy.run(incoming)
    assert result.report["exact_singleton_snapshot"]
    assert np.isfinite(result.data.dataset.x).all()
    assert result.data.dataset.time.values == times.values[1]
    assert result.data.dataset.time.attrs["bounds"] == "time_bounds"
    np.testing.assert_array_equal(result.data.dataset.time_bounds,raw.time_bounds.values[1])
    altered = raw.isel(time=[1]).copy(deep=True)
    altered.attrs.pop("time_basis")
    altered.time.attrs.pop("timezone")
    assert not metpy.compatibility(ctx(altered,target=target)).eligible
    graph=[("bridge.select_time",{"timestamps":[str(times[1])]}),"raster_task.station.metpy_linear"]
    composed = UnifiedAlgorithmPipeline(REG).compose(context,graph)
    xr.testing.assert_equal(composed.data.dataset.x,result.data.dataset.x)


def test_98_regression_kriging_then_metpy_is_geometry_only_not_numeric_connection():
    source = grid(FINE,support="point_estimate")
    cov = grid((0.,1.,2.))
    cov.x.attrs.update(feature_role="covariate", units="1")
    train = stations(KRIGE_POINTS)
    context = ctx(source, observations=train, auxiliaries=(cov,), parameters=STATION_OPTS)
    reg, interp = (REG.get(key) for key in ("station.pykrige_regression","station.metpy_natural_neighbor"))
    prediction = reg.run(context)
    downstream = consume(context,prediction,auxiliaries=())
    native_result = interp.run(downstream)
    assert not native_result.report["parent_numeric_values_used"]
    native = native_result.data.dataset
    perturbed = prediction.data.dataset.copy(deep=True)
    perturbed.x.values += 123
    observed = interp.run(replace(downstream,sources=(EcoDataBundle(perturbed),))).data.dataset
    assert np.isfinite(native.x).all()
    xr.testing.assert_equal(observed.x,native.x)
    assert interp.spec.input_contract["source_roles"] == ["target_geometry"]


def test_87_desktop_binds_independent_catalogued_calibration_and_exports_grid(tmp_path):
    from io import BytesIO
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    model = time_stamp(grid(COARSE,support="point_estimate")).assign_attrs(source_id="verified-main")
    model.rename({"x":"pollutant"}).to_netcdf(tmp_path/"main.nc")
    train = stations(KRIGE_POINTS)
    measured = stations(CAL_POINTS,prefix="cal")
    krige = REG.get("station.pykrige_ordinary").run(ctx(model, target=COARSE,
        observations=train,parameters=STATION_OPTS))
    measured["value"] = 1.15*krige.data.dataset.x.interp(lat=xr.DataArray(measured.latitude,dims="station"),
        lon=xr.DataArray(measured.longitude,dims="station")).values+.4
    for frame, role, filename in ((train,"observations","fit.nc"),
                                  (measured,"calibration_observations","cal.nc")):
        frame = frame.assign(time=frame.time.map(lambda value: value.isoformat()))
        ds = table_dataset(frame, crs="EPSG:4326")
        ds.attrs.update(source_role="measured", time_basis="UTC", temporal_semantics="instantaneous", split="train",
                        ecodata_resource_role=role, ecodata_resource_for="verified-main",
                        ecodata_resource_variable="pollutant", ecodata_resource_provenance="measured")
        ds.to_netcdf(tmp_path/filename)
    scan, _ = Scanner().scan(tmp_path)
    approved = {}
    named = {}
    for i, row in enumerate(scan["rows"],1):
        field_name = "pollutant" if row["name"] == "main.nc" else "value"
        j, field = next((j,f) for j,f in enumerate(row["fields"],1) if f["name"] == field_name)
        name = f"D{i}.F{j}"
        approved[name] = dict(variable_name=field_name,header=field.get("original_header",field_name))
        named[row["name"]] = name
    protocol = make_field_workflow_protocol(scan,{"fields":[named["main.nc"]]}, {}, approved)
    include_training_resources(scan,protocol,approved)
    proposal = dict(graph=dict(nodes=[
        dict(id="estimate",algorithm="station.pykrige_ordinary",parents=[named["main.nc"]],parameters={}),
        dict(id="calibrate",algorithm="bias.station_affine",parents=["estimate"],parameters={}),
    ],output="calibrate"))
    opt = field_workflow_option(proposal,{"id":"kriging-independent-calibration","field_workflow_protocol":protocol})
    file, _, report = field_workflows.execute(scan,opt,full=True,registry=REG)
    with xr.open_dataset(BytesIO(file[1])) as replayed:
        assert replayed.time.values == TIME
        np.testing.assert_allclose(replayed.pollutant,1.15*krige.data.dataset.x+.4)
    assert report["output_read_back"]
