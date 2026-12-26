from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tools.downstream import air5_compare as a
from tools.downstream import air5_verify as review
from tools.downstream.equates_hourly5 import check_range


def test_aqs_frozen_dates_reconstruct_and_match():
    results = review.validate()
    common = results[(results["sample"]=="common") & (results.window=="2019")]
    assert common.hours.tolist() == [288, 288]
    assert common.sites.tolist() == [7, 7]
    assert results[results.window=="2018"].hours.tolist() == [384]
    assert common.peak_ae.iloc[0] < common.peak_ae.iloc[1]
    assert common.rmse.iloc[0] > common.rmse.iloc[1]


@pytest.mark.parametrize("problem", ["unmarked", "whole_file", "truncated", "wrong_position"])
def test_reject_invalid_public_ranges(problem):
    x=SimpleNamespace(status_code=206, content=b"abc", headers={"Content-Range":"bytes 3-5/7", "ETag":"tag"})
    assert check_range(x,3,5) == (b"abc", "tag", 7)
    if problem == "unmarked":
        del x.headers["ETag"]
    if problem == "whole_file":
        x.status_code=200
    if problem == "truncated":
        x.content=b"ab"
    if problem == "wrong_position":
        x.headers["Content-Range"]="bytes 4-6/7"
    with pytest.raises(ValueError):
        check_range(x,3,5)


@pytest.mark.parametrize("model",a.MODELS)
def test_laredo_station_archive_does_not_share_current_footprint(model):
    metres, same=a.position(-99.5152,27.5175,-99.524016,27.507952,model)
    assert not same and 1300 < metres < 1450
    assert a.position(-94.0006,29.9425,-94.000556,29.9425,model)[1]


def test_complete_window_peak_tie_and_day_order():
    pairs=pd.DataFrame({"window":"201905","site":"TX-245-0102","model":a.MODELS[1],
                        "utc":pd.date_range(a.ref.STARTS["201905"],periods=24,freq="h"),
                        "observed_ppb":[4,4]+[3]*22, "modeled_ppb":[1]*23+[6]})
    result=a.metrics(pairs.iloc[::-1])[0]
    assert result.iloc[0].peak_time_ae == 23 and result.iloc[0].peak_ae == 2
    with pytest.raises(ValueError):
        a.metrics(pairs.iloc[1:])
    with pytest.raises(ValueError):
        a.metrics(pd.concat([pairs,pairs.iloc[:1]]))
    with pytest.raises(ValueError):
        a.metrics(pd.concat([pairs,pairs.assign(model=a.MODELS[0],observed_ppb=9)]))


def test_no_time_shift_fill_or_change_of_station_role():
    start=a.ref.STARTS["201905"]
    times=pd.date_range(start,periods=24,freq="h")
    obs=pd.DataFrame(dict(start_utc=times, role="holdout",site="TX-245-0102",
                          longitude=-94.,latitude=30.,o3_ppb=np.arange(24)))
    sim=pd.DataFrame(dict(utc=times,O3_mod=7.,O3_ob=np.arange(24)+.3,Longitude=-94.,Latitude=30.))
    def align(raw, output):
        return a.align(a.MODELS[1],"201905","TX-245-0102",raw,output)
    rows, _=align(obs,sim)
    np.testing.assert_array_equal(rows.observed_ppb,obs.o3_ppb)
    assert align(obs,sim.iloc[:23])[0] is None
    with pytest.raises(ValueError):
        align(obs.assign(role="review"),sim)
    with pytest.raises(ValueError):
        align(obs,sim.assign(utc=times+a.HOUR))
    with pytest.raises(ValueError):
        align(obs,sim.assign(O3_mod=-999))


def test_reject_changed_held_site_manifest(tmp_path):
    import shutil
    for name in ("archive.json","coverage.csv","paired.csv","station.csv","summary.csv"):
        shutil.copyfile(a.HERE/name,tmp_path/name)
    registry=pd.read_csv(tmp_path/"coverage.csv")
    registry.loc[0,"observed_hours"]=23
    registry.to_csv(tmp_path/"coverage.csv",index=False)
    with pytest.raises(ValueError, match="coverage"):
        review.validate(tmp_path)


def test_substituted_observations_and_published_runs_rejected(tmp_path):
    import json

    (tmp_path/"aqs2019.csv").write_bytes(b"start_utc,site,role,ozone")
    with pytest.raises(ValueError, match="AQS samples"):
        a.observation_panel(tmp_path, "2019")
    sources = json.loads((a.HERE/"archive.json").read_bytes())["sources"]
    a.check_sources(sources[::-1])
    sources[-1]["sha256"] = "0"*64
    with pytest.raises(ValueError, match="Published site"):
        a.check_sources(sources)


def test_real_example_headers_do_not_supply_the_seven_starts():
    import json

    cmaq, camx = json.loads((a.HERE/"example_ic.json").read_bytes())
    assert cmaq["metadata"]["SDATE"] == 2018182 and len(cmaq["screening"]) == 4
    assert camx["metadata"]["SDATE"] == 2016162 and len(camx["screening"]) == 3
    for report in (cmaq, camx):
        assert all("wrong_start" in reasons for reasons in report["screening"].values())


def test_start_match_is_never_an_acceptance(monkeypatch):
    from io import BytesIO
    from tools.downstream import air5_initial as ic

    meta = dict(SDATE=2018182, STIME=0, NCOLS=459, NROWS=299, NLAYS=35, records=1, fields="O3")
    monkeypatch.setattr(ic, "parse_head", lambda *_: meta)
    meta["SDATE"] = 2018196  # July 15
    report = ic.inspect_ic(BytesIO(b"x"), 1, "CMAQ", "sample")
    matches = [v for v in report["screening"].values() if "wrong_start" not in v]
    assert matches == [["complete_project_review_required"]]
    meta["NCOLS"] = 100
    report = ic.inspect_ic(BytesIO(b"x"), 1, "CMAQ", "sample")
    assert all("not_12US1_shape" in reasons for reasons in report["screening"].values())
