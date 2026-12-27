"""Verify local-day provenance and keep the graph training prefix out of application."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import paired_regimes
from ecodata.desktop.group_graph_trials import unary
from tools.downstream.epa_day_support import read_sites, add_bounds


def fixture(tmp_path):
    n = np.arange(245)
    dates = pd.date_range("2018-02-01", periods=n.size)
    base = 11. + np.sin(n * .83)
    frame = pd.DataFrame(dict(grid_time=dates, station="A", latitude=38., longitude=-76.,
                              observed=base + np.cos(n * .6), background=base, idw=base-.05))
    frame.attrs.update(pollutant="PM25", sites=[(10010001+i, (38., -76.+.1*i)) for i in range(3)])
    path = tmp_path / "sites.csv"
    pd.DataFrame({"State Code": ["01"]*3, "County Code":"001", "Site Number":["0001","0002","0003"],
                  "GMT Offset":"-5", "Latitude":"38", "Longitude":[-76., -75.9, -75.8], "Datum":"WGS84",
                  "Site Established Date":"2010-01-01", "Site Closed Date":"", "Extraction Date":"2020-01-01"}
                 ).to_csv(path,index=False)
    return frame, read_sites(path)


@pytest.mark.parametrize(("field","value"), [
    ("GMT Offset","-6"), ("Datum","NAD27"), ("Longitude","-74."), ("GMT Offset",""),
    ("Site Established Date","2019-01-01"), ("Site Closed Date","2018-03-01")])
def test_mismatched_donor_rejected(tmp_path, field, value):
    frame, table = fixture(tmp_path)
    table.loc["010010002", field] = value
    with pytest.raises(ValueError):
        add_bounds(frame, table)


def test_no_silent_replacement_of_different_intervals(tmp_path):
    frame, table = fixture(tmp_path)
    bounded = add_bounds(frame, table)
    assert "interval_start" not in frame
    pd.testing.assert_frame_equal(add_bounds(bounded, table), bounded)
    bounded["interval_end"] -= pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="Conflicting"):
        add_bounds(bounded, table)


def test_real_graph_only_applies_after_the_fitting_prefix(tmp_path, monkeypatch):
    from ecodata.algorithms import paired_station_search as search
    from ecodata.algorithms.registered_graph import graph_signature
    frame, table = fixture(tmp_path)
    frame = add_bounds(frame, table)
    dates = pd.DatetimeIndex(frame.grid_time)
    for name, column in [("application_input", "background"), ("candidate", "idw")]:
        ds = xr.Dataset({"PM25": ("time", frame[column].to_numpy(), {"units":"ug/m3"})},
                        coords={"time":dates})
        ds.to_netcdf(tmp_path / (name + ".nc"), engine="h5netcdf")
    protocol = dict(train_times=dates[:60], test_times=dates[-60:], intervals_verified=True,
                    temporal_semantics="mean")
    station = dict(station="A", paired_protocol=protocol, candidate_product=tmp_path/"candidate.nc",
                   candidate_frozen_before_confirmation=True, best=dict(key="idw", quality=dict(status="PASS")))
    graph = unary("bias.prior_series_affine")
    request = dict(variable="PM25", unit="ug/m3", temporal_semantics="mean", nonnegative=True,
                   recommended_graphs=[dict(graph=graph)], recommendation_isolation=dict(status="RESERVED"))
    real = search.predict_partition
    seen = []

    def check(graph, training, query, *a, **kw):
        assert training.grid_time.max() < query.grid_time.min()
        assert "observed" not in query
        assert query.interval_start.min() >= training.interval_end.max()
        seen.append(len(query))
        return real(graph, training, query, *a, **kw)

    monkeypatch.setattr(search, "predict_partition", check)
    report, _ = paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
    support = report["graph_support"][graph_signature(graph)]
    assert support["training_pairs"] == support["fit_background_rows"] == 60
    assert support["application_rows"] == 185 and set(seen) == {185}
    protocol["intervals_verified"] = False
    with pytest.raises(ValueError, match="verified matching"):
        paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
