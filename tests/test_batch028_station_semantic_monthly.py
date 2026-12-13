"""Run the exact core resampler and independent earlier complete-month station fit."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch026_station_grid_gap_nearest import APP, OLD, V, daily
from test_batch027_station_semantic_day import native

A="temporal.semantic_resample"
B="fusion.station_grid_monthly_ratio"
F=np.linspace(.7,2.3,12)


def monthly(path, *, move=0., prior=0., partial=False):
    path.mkdir()
    current=native(APP)
    history=native(OLD,role="historical_simulation")
    current[V].values[17,3,3]+=move
    old_value=history[V].values[:,3,3].reshape(-1,2).sum(axis=1)
    now_value=current[V].values[:,3,3].reshape(-1,2).sum(axis=1)
    keep=(20.+np.arange(len(APP))%19).astype(float)
    holes=[8,31];keep[holes]=np.nan
    gauge=daily(APP,keep[:,None,None],site=True,role="observations")
    old_site=daily(OLD,(old_value*(F[OLD.month-1]+prior))[:,None,None],site=True,role="training_reference")
    for d in (gauge,old_site):
        d[V].attrs["physical_definition"]="UTC daily accumulated precipitation depth"
    if partial:
        history=history.isel(time=slice(2,None))
        old_site=old_site.isel(time=slice(1,None))
    for i,d in enumerate([current,gauge,history,old_site]):
        d.to_netcdf(path/f"{i:02}.nc")
    sc,_=Scanner().scan(path)
    refs=[next(f"D{i}.F{j}" for j,z in enumerate(src["fields"],1) if z["name"]==V)
          for i,src in enumerate(sc["rows"],1)]
    nodes=[dict(id="daily",algorithm=A,parents=[refs[0]],parameters=dict(target_time_frequency="1D")),
           dict(id="monthly",algorithm=B,parents=["daily"],parameters={})]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="monthly"),variable=V),
                  dict(id="monthly-exact-complete-prior",field_workflow_protocol=make_field_workflow_protocol(sc,dict(fields=refs),{},{})))
    verify(sc,[row])
    if partial:
        assert not row["field_trial_passed"]
        assert "complete earlier UTC model months" in row["field_trials"][-1]["failure"]["reason"]
        return
    assert row["field_trial_passed"],row["field_trials"]
    result=selected_result(sc,row)
    info,=result["original_report"]
    assert info["output_read_back"] and [e["algorithm"] for e in info["executed_graph"]["nodes"]]==[A,B]
    report=next(x["outputs"]["field"]["metadata"]["report"] for x in info["trace"] if x["operation"]==B)
    assert report["training_pairs"]==366 and report["filled"]==2 and not report["reference_used"]
    np.testing.assert_allclose(report["coefficients"]["monthly_ratio"],F+prior,rtol=0,atol=1e-11)
    with xr.open_dataset(BytesIO(result["files"][0][1])) as out:
        output=out[V].values[:,0,0]
        np.testing.assert_array_equal(output[np.isfinite(keep)],keep[np.isfinite(keep)])
        np.testing.assert_allclose(output[holes],now_value[holes]*(F[APP.month[holes]-1]+prior),rtol=0,atol=1e-11)
        np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(out[V+"__recovered"]),holes)
    return output


def test_actual_12_whole_utc_months_and_causal_model_half_day(tmp_path):
    p=monthly(tmp_path/"complete")
    a=monthly(tmp_path/"A-only",move=4.)
    z=monthly(tmp_path/"earlier-gauge-only",prior=.16)
    assert np.flatnonzero(abs(a-p)>1e-10).tolist()==[8]
    assert a[8]-p[8]==pytest.approx(4.*F[APP.month[8]-1])
    assert np.flatnonzero(abs(z-p)>1e-10).tolist()==[8,31]


def test_partial_earlier_month_cannot_count_as_complete(tmp_path):
    monthly(tmp_path/"incomplete-month",partial=True)
