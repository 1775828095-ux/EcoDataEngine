"""Genuine interior linear rain estimate and same-site independent historical monthly fit."""
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator

import test_batch028_station_grid_cubic_gap as fixture
import test_batch040_cubic_monthly_exact_replay as historic

MONTHLY="fusion.station_grid_monthly_ratio"

def independent_linear(src):
    d=src.copy()
    for k in np.flatnonzero(np.isnan(src).any((1,2))):
        z=d[k].ravel();m=np.isfinite(z)
        z[~m]=LinearNDInterpolator(fixture.XY[m],z[m])(fixture.XY[~m])
    return d


def use_linear_fixture(monkeypatch):
    monkeypatch.setattr(fixture,"A","reconstruction.grid_gap_linear")
    monkeypatch.setattr(fixture,"B",MONTHLY)
    monkeypatch.setattr(fixture,"actual_cubic",independent_linear)
    old=fixture.edition
    def edited(root,*,move=0.,**kwargs):
        sc,row,obs,expect=old(root,move=0.,**kwargs)
        if move:
            path=root/"00.nc"
            with xr.open_dataset(path) as loaded:raw=loaded.load()
            raw[fixture.V].values[8,2:5,2:5]+=move
            raw.to_netcdf(path)
            expect=independent_linear(raw[fixture.V].values)[:,3,3]
            sc,_=fixture.Scanner().scan(root)
            ids=[next(f"D{i}.F{j}" for j,x in enumerate(member["fields"],1) if x["name"]==fixture.V)
                 for i,member in enumerate(sc["rows"],1)]
            spec=dict(nodes=[dict(id="recover",algorithm=fixture.A,parents=[ids[0]],parameters=fixture.MODES),
                             dict(id="ratio",algorithm=MONTHLY,parents=["recover"],parameters={})],output="ratio")
            protocol=fixture.make_field_workflow_protocol(sc,dict(fields=ids),{},{})
            row=fixture.field_workflow_option(dict(graph=spec,variable=fixture.V),
                      dict(id="independent-actual-linear-intervention",field_workflow_protocol=protocol))
        return sc,row,obs,expect
    monkeypatch.setattr(fixture,"edition",edited)


def selected(path,**kwargs):
    from io import BytesIO

    sc,row,g,estimate=fixture.edition(path,**kwargs)
    fixture.verify(sc,[row])
    assert row["field_trial_passed"],row["field_trials"]
    out=fixture.selected_result(sc,row)
    review,=out["original_report"]
    assert review["output_read_back"] and not review.get("formal_acceptance")
    trace=next(q["outputs"]["field"]["metadata"]["report"] for q in review["trace"] if q["operation"]==MONTHLY)
    proof=trace["historical_replay"]["checked_linear_grid_gap"]
    assert proof["complete_earlier_utc_calendar_months"] and trace["training_pairs"]==366
    assert not trace["reference_used"] and proof["application"]["recovered_model_cells"]==1
    assert proof["earlier"]["recovered_model_cells"]==3
    with xr.open_dataset(BytesIO(out["files"][0][1])) as saved:
        y=saved[fixture.V].values[:,0,0]
        r=g[fixture.V].values[:,0,0]
        np.testing.assert_array_equal(np.flatnonzero(saved[fixture.V+"__recovered"]),[8,31])
        np.testing.assert_array_equal(y[np.isfinite(r)],r[np.isfinite(r)])
        np.testing.assert_array_equal(saved.time_bounds,g.time_bounds)
        return y.copy(),estimate


def test_true_linear_native_monthly_gauge_causal(tmp_path,monkeypatch):
    use_linear_fixture(monkeypatch)
    baseline,b=selected(tmp_path/"full")
    changed,bb=selected(tmp_path/"only-native-donor",move=2.6)
    measured,_=selected(tmp_path/"only-older-original-gauge",prior_move=.18)
    assert np.flatnonzero(abs(changed-baseline)>1e-9).tolist()==[8]
    assert changed[8]-baseline[8]==pytest.approx(fixture.FACTOR*(bb[8]-b[8]))
    assert np.flatnonzero(abs(measured-baseline)>1e-9).tolist()==[8,31]


def test_linear_monthly_strict_day_cutoff_and_real_historical_support(tmp_path,monkeypatch):
    use_linear_fixture(monkeypatch)
    historic.test_monthly_native_cubic_refuses_partial_month_train_or_improper_grid(tmp_path,monkeypatch)
