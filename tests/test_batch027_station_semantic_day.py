"""Scanner → station-ratio verifies true, complete UTC model accumulation."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch026_station_grid_gap_nearest import V, daily, APP, OLD, LON


def native(dates, *, role=None):
    time = pd.date_range(dates[0], periods=2*len(dates), freq="12h")
    amounts = 4. + (np.arange(len(time)) % 29)[:, None] * .23 + np.arange(49)[None, :] * .019
    amounts = amounts.reshape(len(time), 7, 7)
    source = daily(time, amounts, role=role)
    end = time + pd.Timedelta(hours=12)
    source = source.assign_coords(time=end)
    source.time.attrs.update(time_basis="UTC", bounds="time_bounds")
    source.time_bounds.values[:] = np.column_stack((time, end))
    source.time.encoding["units"] = source.time_bounds.encoding["units"] = "hours since 1990-01-01"
    source[V].attrs.update(units="mm", physical_definition="UTC 12-hour accumulated precipitation depth")
    return source


def option(path, *, move=0., fit_move=0., fault=None):
    path.mkdir()
    live = native(APP)
    past = native(OLD, role="historical_simulation")
    live[V].values[17,3,3] += move
    earlier = past[V].values[:,3:4,3:4].reshape(-1,2,1,1).sum(axis=1)
    now = live[V].values[:,3,3].reshape(-1,2).sum(axis=1)
    measured = (19.+np.arange(len(APP))%13)[:,None,None]
    measured[[8,31]] = np.nan
    source = daily(APP, measured, site=True, role="observations")
    historical = daily(OLD, earlier*(1.71+fit_move), site=True, role="training_reference")
    for d in (source, historical):
        d[V].attrs["physical_definition"] = "UTC daily accumulated precipitation depth"
    if fault=="held":
        historical.attrs["split"]="final_test"
    if fault=="clock":
        past.time_bounds.values[24,0]+=np.timedelta64(1,"h")
    if fault=="bad-unit":
        past[V].attrs["units"]="mm/day"
    if fault=="model-as-gauge":
        source.attrs["source_role"]="model_estimate"
    if fault=="missing":
        live[V].values[17,3,3]=np.nan
    if fault=="grid":
        past=past.assign_coords(lon=np.asarray(LON)+.001)
    if fault=="station":
        historical.attrs["station_id"]="another-genuine-station"
    if fault=="relocated-amount":
        live[V].attrs["physical_definition"]="instantaneous ice height"
    for i,d in enumerate([live,source,past,historical]):
        d.to_netcdf(path/f"{i:02}.nc")
    scan,_=Scanner().scan(path)
    fields=[next(f"D{i}.F{j}" for j,z in enumerate(row["fields"],1) if z["name"]==V)
            for i,row in enumerate(scan["rows"],1)]
    protocols=make_field_workflow_protocol(scan,{"fields":fields},{},{})
    nodes=[dict(id="resample",algorithm="temporal.semantic",parents=[fields[0]],
             parameters={"target_time_frequency":"1D"}),
           dict(id="station-ratio",algorithm="fusion.station_grid_ratio",parents=["resample"],parameters={})]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="station-ratio"),variable=V),
          dict(id="verified-full-half-days",field_workflow_protocol=protocols))
    return scan,row,source,now


def selected(path, **kw):
    scan,row,station,expected=option(path,**kw)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    final=selected_result(scan,row)
    report,=final["original_report"]
    assert [n["algorithm"] for n in report["executed_graph"]["nodes"]]==[
        "temporal.semantic","fusion.station_grid_ratio"]
    rr=next(n["outputs"]["field"]["metadata"]["report"] for n in report["trace"]
            if n["operation"]=="fusion.station_grid_ratio")
    assert rr["training_pairs"]==366 and rr["filled"]==2 and not rr["reference_used"]
    receipt=rr["historical_replay"]
    assert not receipt["application_labels_used_for_fitting"]
    assert receipt["native_half_day_rain_aggregation"]["earlier_native_intervals"]==732
    with xr.open_dataset(BytesIO(final["files"][0][1])) as got:
        values=got[V].values[:,0,0].copy()
        assert got[V].attrs["units"]=="mm/day"
        target=station[V].values[:,0,0]
        valid=np.isfinite(target)
        np.testing.assert_array_equal(values[valid],target[valid])
        np.testing.assert_allclose(values[~valid],expected[~valid]*(1.71+kw.get("fit_move",0.)),rtol=0,atol=1e-9)
        np.testing.assert_array_equal(got.time_bounds,station.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(got[V+"__recovered"].values),[8,31])
    return values


def test_measured_gauge_and_both_native_daily_model_amounts_with_earlier_replay(tmp_path):
    before=selected(tmp_path/"base")
    move=selected(tmp_path/"last-half-of-day",move=4.)
    old=selected(tmp_path/"prior-gauge-only",fit_move=.2)
    assert np.flatnonzero(abs(move-before)>1e-9).tolist()==[8]
    assert move[8]-before[8]==pytest.approx(6.84)
    assert np.flatnonzero(abs(old-before)>1e-9).tolist()==[8,31]


@pytest.mark.parametrize("fault,reason",[
    ("held","Missing checked earlier"),
    ("clock","contiguous complete UTC 12-hour"),
    ("bad-unit","12-hour model depth"),
    ("model-as-gauge","declared measured provenance"),
    ("missing","finite and nonnegative"),
    ("grid","same native role, axes"),
    ("station","different physical station"),
    ("relocated-amount","12-hour model depth"),
])
def test_no_scope_fabrication(tmp_path, fault, reason):
    from contextlib import ExitStack

    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs

    registry=platform_registry()
    scan,row,_,_=option(tmp_path/"negative",fault=fault)
    with pytest.raises(ValueError,match=reason), ExitStack() as stack:
        context,graph,_=bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,full=True,
             resources=row.get("resource_bindings"),variable=V,registry=registry,task_id=row["task"])
        UnifiedAlgorithmPipeline(registry).run_graph(context,graph,auto_bridge=False,allow_method_replanning=False)
