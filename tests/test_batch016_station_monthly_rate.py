"""Selected desktop test: ratio-filled station rate provenance survives xclim aggregation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.open_source_stations import installed
from ecodata.desktop.field_workflows import verify
from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write,_out


@pytest.mark.skipif(installed("xclim") is None, reason="official xclim optional backend unavailable")
@pytest.mark.parametrize("bad_sum",[False,True])
def test_actual_station_daily_rate_monthly_records_recovered_utc_day_never_relabels_as_total(tmp_path: Path,bad_sum):
    native=(8.+np.arange(60)%13).astype(float)
    actual=(14.+np.arange(60)%7).astype(float)
    gap=41
    earlier=(7.+np.arange(366)%19).astype(float)
    def values(t): return t[:,None,None]
    _write(tmp_path,"a-application-grid.nc","actual-model","2024-01-01",60,values=values(native))
    _write(tmp_path,"b-current-gauge.nc","actual-gauge","2024-01-01",60,station=True,station_id="actual-gauge",
            role="observations",link="actual-model",holes=(gap,),values=values(actual))
    _write(tmp_path,"c-older-model.nc","actual-model","2020-01-01",366,role="historical_simulation",
           link="actual-model",values=values(earlier))
    _write(tmp_path,"d-older-gauge.nc","actual-gauge","2020-01-01",366,station=True,station_id="actual-gauge",
           role="training_reference",link="actual-gauge",values=values(1.65*earlier))
    s,_=Scanner().scan(tmp_path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,x in enumerate(r["fields"],1) if x["name"]=="precip")
         for i,r in enumerate(s["rows"],1)}
    protocol=make_field_workflow_protocol(s,{"fields":list(ids.values())},{},{})
    opts={"statistic":"sum" if bad_sum else "mean","temporal_semantics":"interval_total" if bad_sum else "interval_mean",
          "target_frequency":"MS","ape_complete_periods":True}
    graph=dict(nodes=[dict(id="a",algorithm="fusion.station_grid_ratio",parents=[ids["a-application-grid.nc"]],
                           parameters={"sampling":"nearest"}),
                      dict(id="b",algorithm="temporal.xclim_statistics",parents=["a"],parameters=opts)],output="b")
    row=field_workflow_option(dict(graph=graph,variable="precip"),dict(id="complete-station-month-meaning",field_workflow_protocol=protocol))
    if bad_sum:
        verify(s,[row])
        assert not row["field_trial_passed"]
        assert "rates in mm/day" in row["field_trials"][-1]["failure"]["reason"]
        return
    ds,rep=_out(s,row,verified=True)
    actual[gap]=1.65*native[gap]
    np.testing.assert_allclose(ds.precip.values[:,0,0],[np.mean(actual[:31]),np.mean(actual[31:])])
    np.testing.assert_array_equal(ds.time_bounds,np.array([["2024-01-01","2024-02-01"],["2024-02-01","2024-03-01"]],dtype="datetime64[ns]"))
    np.testing.assert_array_equal(ds.station_grid_filled_utc_day,np.array(["2024-02-11"],dtype="datetime64[ns]"))
    np.testing.assert_array_equal(ds.station_grid_estimated_day_count.values[:,0,0],[0,1])
    np.testing.assert_array_equal(ds.station_grid_retained_day_count.values[:,0,0],[31,28])
    assert ds.precip.attrs["units"]=="mm/day" and "recovery_mask" not in ds.precip.attrs
    summary=next(t["outputs"]["field"]["metadata"]["report"] for t in rep["trace"] if t["operation"]=="temporal.xclim_statistics")
    assert summary["upstream_daily_station_fills"]["filled_utc_days"]==["2024-02-11"]


def test_combined_upstream_mask_is_not_misrepresented_as_immediate_ratio_fills():
    import xarray as xr
    from ecodata.algorithms.open_source_time import _carry_station_rate_days

    time = pd.date_range("2024-01-01", periods=31, freq="D")
    source = xr.Dataset({"precip": (("time","lat","lon"),np.ones((31,1,1)),{"recovery_mask":"restored"}),
                         "restored": (("time","lat","lon"),np.isin(np.arange(31),[3,17]).astype("uint8")[:,None,None]),
                         "time_bounds": (("time","bounds"),np.column_stack((time.values,(time+pd.Timedelta(days=1)).values)))},
                        coords=dict(time=time,lat=[30.],lon=[110.]),attrs=dict(time_basis="UTC"))
    monthly = xr.Dataset(coords=dict(time=time[:1],lat=[30.],lon=[110.]))
    periods = (time[:1],pd.DatetimeIndex(["2024-02-01"]),np.array([31]))
    assert _carry_station_rate_days(source,monthly,"precip",periods,immediate_fill_count=1) is None
    assert "station_grid_estimated_day_count" not in monthly
