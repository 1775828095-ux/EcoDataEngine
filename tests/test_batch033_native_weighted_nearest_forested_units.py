"""Complete inputs and a causal numerical test of the actual registered B."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch003_forest_skip import scientific_case
from test_batch021_history_output_directions import graph, netcdf, run
from test_raster_pchip_scoped_interval import ctx, hour, VAR


def weighted_sources(instant):
    t = hour(5)
    if instant:
        t = t.drop_vars("time_bounds")
        t.time.attrs.pop("bounds")
        t[VAR].attrs["temporal_semantics"] = "instantaneous"
    p = t.copy(deep=True)
    rng = np.random.default_rng(330021)
    for d, scale, name in [(t, .4, "native-model-a-air-temperature"), (p, .55, "native-model-b-air-temperature")]:
        d.attrs.update(source_id=name)
        # Fixed common physical field, two controlled independent errors and
        # their known per-cell standard deviations (not estimated from holdout).
        std = scale + .025 * np.indices(d[VAR].shape).sum(axis=0)
        d[VAR].values[:] += rng.normal(0, std)
        d["uncertainty"] = d[VAR].copy(data=std).assign_attrs(
            units="K", uncertainty_kind="standard_deviation", uncertainty_for_variable=VAR)
    return t, p


@pytest.mark.parametrize("instant", [False, True])
def test_021_weighted_nearest_tracks_real_donor_at_actual_utc_support(instant):
    t, p = weighted_sources(instant)
    keep = [1, 3]
    request = t.time.values[keep] + (np.timedelta64(16, "m") if instant else np.timedelta64(0, "m"))
    c = replace(ctx(t), sources=(EcoDataBundle(t), EcoDataBundle(p)),
                parameters={"raster_target_times": [str(x) for x in request]})
    A = ("weight", "fusion.uncertainty_weighted", ["source:0", "source:1"], {})
    B = ("nearest", "temporal.raster_nearest", ["weight"], {})
    actual = run(c, graph(A, B)).data.dataset
    expected = (t[VAR]/t.uncertainty**2 + p[VAR]/p.uncertainty**2)/(1/t.uncertainty**2+1/p.uncertainty**2)
    expected_sigma = np.sqrt(1/(1/t.uncertainty**2+1/p.uncertainty**2))
    np.testing.assert_allclose(actual[VAR], expected.isel(time=keep), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(actual.time.values, request)
    if instant:
        assert "uncertainty" not in actual and "time_bounds" not in actual
        assert actual[VAR].attrs["source_role"] == "model_estimate"
        np.testing.assert_array_equal(actual.temporal_nearest_donor_time, t.time.values[keep])
        name = "temporal_nearest_donor_standard_deviation"
        assert actual[name].attrs["applies_to"] == "temporal_nearest_donor_time"
    else:
        name = "uncertainty"
        np.testing.assert_array_equal(actual.time_bounds, t.time_bounds.isel(time=keep))
    np.testing.assert_allclose(actual[name], expected_sigma.isel(time=keep), atol=1e-12)
    bigger = t.copy(deep=True)
    bigger[VAR].values[1, 2, 3] += .72
    bigger[VAR].values[2, 2, 3] += 3.0  # not B's actual nearest donor
    moved = run(replace(c, sources=(EcoDataBundle(bigger), c.sources[1])), graph(A, B)).data.dataset
    delta = (moved[VAR]-actual[VAR]).values
    assert np.argwhere(abs(delta)>1e-10).tolist() == [[0, 2, 3]]
    assert delta[0,2,3] == pytest.approx(float(.72/(1+(t.uncertainty/p.uncertainty).values[1,2,3]**2)))
    wrong_time = t.time.values[0]-np.timedelta64(16, "m") if instant else request[0]+np.timedelta64(1, "m")
    with pytest.raises(ValueError, match="bracketed|cannot move an interval"):
        run(replace(c, parameters={"raster_target_times":[str(wrong_time)]}), graph(A, B))
    file,_ = artifact(actual,"weighted-nearest-proof.nc", VAR)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        xr.testing.assert_equal(reopened[name],actual[name])
        xr.testing.assert_equal(reopened[VAR],actual[VAR])
        if instant:
            xr.testing.assert_equal(reopened.temporal_nearest_donor_time,actual.temporal_nearest_donor_time)
    print(json.dumps(dict(case=21, actual_b_only_changes_at_one_cell=float(delta[0,2,3]),
        actual_utc_source_intervals_preserved=not instant, new_instant_sigma_donor_only=instant,
        target_labels_count=len(request), native_unselected_donor_inert=True, netcdf=True)))


def test_096_forest_recovery_actual_volume_fraction_is_scaled_and_mask_unchanged():
    c,_ = scientific_case()
    raw = c.sources[0].dataset
    v = c.variable
    with_sigma = raw.copy(deep=True)
    with_sigma['uncertainty'] = xr.full_like(with_sigma[v], .031).assign_attrs(
        units='1', uncertainty_kind='standard_deviation', uncertainty_for_variable=v)
    c = replace(c, sources=(EcoDataBundle(with_sigma),), model_constraints={"unit":"1","output_unit":"%"})
    A = ("forest", "reconstruction.prior_grid_forest", ["source:0"], {"grid_predictor_features":["lai","rain"]})
    B = ("percent", "units.harmonize", ["forest"], {"target_unit":"%"})
    fit = run(replace(c, model_constraints={"unit":"1"}), graph(A))
    native = fit.data.dataset
    actual = run(c, graph(A, B)).data.dataset
    assert native[v].shape == (14,8,8) and np.isfinite(actual[v]).all()
    np.testing.assert_allclose(actual[v], 100*native[v], rtol=0, atol=1e-10)
    mask = ~np.isfinite(raw[v].values)
    np.testing.assert_array_equal(actual.prior_grid_forest_recovered, mask)
    assert np.array_equal(np.isnan(actual.uncertainty.values), mask)
    np.testing.assert_allclose(actual.uncertainty.values[~mask], 3.1, rtol=0, atol=1e-11)
    alternate = c.auxiliaries[0].copy(deep=True)
    alternate.training_target.values[:10] += .076
    moved = run(replace(c, auxiliaries=(alternate,)), graph(A,B)).data.dataset
    change = (moved[v]-actual[v]).values
    assert np.count_nonzero(abs(change)>1e-10) == int(mask.sum())
    np.testing.assert_allclose(change[mask], 7.6, atol=1e-10)
    with pytest.raises(ValueError, match="dimensional|convert|compatible"):
        run(replace(c, model_constraints={"unit":"1"}),graph(A,(*B[:3], {"target_unit":"K"})))
    netcdf(actual,v)
    print(json.dumps(dict(case=96, native_earlier_training_cells=640, actual_forest_holes=int(mask.sum()),
        actual_B_only_shift_percent=change[mask].tolist(), native_rest_invariant=True, uncertainty_only_where_known=True,
        true_fraction_to_percentage=True, netcdf=True)))
