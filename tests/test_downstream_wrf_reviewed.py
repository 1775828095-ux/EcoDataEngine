"""WRF platform delivery uses the full existing review, regardless of weather scores."""
from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.models import wrf_sst_review as platform
from tools.downstream import wrf_reviewed as reviewed
from tools.downstream import wrf_sst_history as history
from tools.downstream import wrf_portable

DATE = datetime(2023,4,17,tzinfo=timezone.utc)


def group(held=False, shift=1):
    ns = 16
    grid = np.arange(ns)
    x = (grid%4).astype(float)
    y = (grid//4).astype(float)
    portion = "independent_validation" if held else "search_validation"
    xy = dict(site=grid + (ns if held else 0),time=pd.date_range("2022-11-01" if held else "2022-09-01",periods=9),
              lon=("site",x+(.25 if held else 0)),lat=("site",y))
    source = np.arange(9)[:,None]*.01 + grid[None,:]*.05 + 290.
    a,b,c = [platform.temperature(z,xy,("time","site")) for z in (source,source+4.,source+shift)]
    c.attrs.update(split=portion,spatial_semantics="point")
    return a,b,c


def native():
    xy = dict(lon=(("y","x"),[[1.,2.]]),lat=(("y","x"),[[3.,4.]]))
    a,b = [platform.temperature(np.array([[v,295.]],dtype="f4"),xy,("y","x")) for v in (290.,294.)]
    return a,b,np.array([[True,False]])


def test_true_review_controls_written_field():
    dev,held = group(),group(True)
    frozen = platform.select(dev,held,DATE)
    assert frozen["selected_share"] == .75 and frozen["default"] == "platform_fusion"
    result, audit = platform.apply_locked(frozen,DATE,*native())
    assert audit["changed_cells"] == 1
    assert result.tolist() == [[291.,295.]]
    assert "changed_cells" not in frozen
    assert not frozen["downstream_observations_used"]


def test_holdout_can_only_veto_never_change_search_choice():
    dev,held = group(),group(True,-2)
    frozen = platform.select(dev,held,DATE)
    assert frozen["selected_share"] == .75
    assert frozen["checks"]["GFS"]["status"] == "CONFIRMATION_FAILED"
    result, audit = platform.apply_locked(frozen,DATE,*native())
    assert audit["default"] == "original_GFS" and audit["changed_cells"] == 0
    assert result.tolist() == [[290.,295.]]
    with pytest.raises(ValueError,match="decision mismatch"):
        platform.apply_locked(dict(frozen,default="platform_fusion"),DATE,*native())


def test_review_rejects_overlap_wrong_units_and_future_references():
    with pytest.raises(ValueError,match="overlap"):
        platform.select(group(),tuple(a.assign_coords(site=np.arange(16)) for a in group(True)),DATE)
    with pytest.raises(ValueError,match="precede"):
        platform.select(group(),group(True),datetime(2022,11,5,tzinfo=timezone.utc))
    a,b,c = group(True)
    c.attrs["units"] = "degC"
    with pytest.raises(ValueError,match="units"):
        platform.select(group(),(a,b,c),DATE)
    c.attrs.update(units="K",split="test")
    with pytest.raises(ValueError,match="buoy"):
        platform.select(group(),(a,b,c),DATE)


def test_same_geometry_and_primary_retention():
    a,b,mask = native()
    b.coords["lat"] = b.coords["lat"] + .1
    with pytest.raises(ValueError,match="support"):
        platform.predict(a,b,.75)
    a,b,mask = native()
    b.values[0,1]=300.
    with pytest.raises(ValueError,match="outside common"):
        platform.apply_locked(platform.select(group(),group(True),DATE),DATE,a,b,mask)


def test_reviewed_arm_is_never_the_unreviewed_replacement():
    assert "single fixed platform" in wrf_portable.STEPS["review"][1]
    assert "replacement" not in wrf_portable.STEPS["review"][1]
    assert "single fixed replacement" in wrf_portable.STEPS["update"][1]
    assert reviewed.ARMS == ("single","fixed","platform")
    assert not set(history.TRIALS)&set(reviewed.asof.CYCLES)


def test_registered_noaa_sources_are_pinned():
    pins = json.loads(reviewed.PIN.read_text(encoding="utf8"))
    for key in history.TRIALS:
        r = pins[key]
        assert r["bytes"]>0 and len(r["sha256"])==64
        assert datetime.fromisoformat(r["server_last_modified"]) < datetime.strptime(key,"%Y%m%d").replace(tzinfo=timezone.utc)


def test_archive_reuse_requires_identical_staging_for_all_arms(tmp_path):
    import io
    import tarfile

    def seed(name, arms, altered=None):
        path = tmp_path / name
        with tarfile.open(path, "x") as dest:
            for arm in arms:
                for key in ("geo_em.d01.nc","namelist.wps","namelist.input",*reviewed.baseline.MET):
                    value = b"other" if (arm,key)==altered else b"original"
                    item = tarfile.TarInfo(arm+"/"+key)
                    item.size = len(value)
                    dest.addfile(item,io.BytesIO(value))
        return path
    previous = seed("old.tar",("single","fixed","replacement"))
    current = seed("new.tar",reviewed.ARMS)
    result = reviewed.identical_inputs(current, previous)
    assert result["platform"]["prior_arm"] == "single"
    changed = seed("other.tar",reviewed.ARMS,("platform",reviewed.baseline.MET[0]))
    with pytest.raises(ValueError,match="input differs"):
        reviewed.identical_inputs(changed, previous)


def test_locked_choice_or_time_cannot_be_silently_overridden(tmp_path,monkeypatch):
    frozen = reviewed.locked_decision()
    assert frozen["decision"]["checks"]["GFS"]["status"] == "TRIAL_AVAILABLE"
    frozen["decision"]["default"] = "platform_fusion"
    override = tmp_path / "override.json"
    override.write_text(json.dumps(frozen),encoding="utf8")
    monkeypatch.setattr(reviewed,"LOCK",override)
    with pytest.raises(ValueError,match="pre-cycle"):
        reviewed.locked_decision()
    held = group(True)
    t = held[0].time.values.copy()
    t[2] = np.datetime64("NaT")
    with pytest.raises(ValueError,match="precede"):
        platform.select(group(),tuple(a.assign_coords(time=t) for a in held),DATE)


def test_mask_must_match_grid_and_be_boolean():
    primary,support,mask = native()
    frozen = platform.select(group(),group(True),DATE)
    for bad in (mask.ravel(),mask.astype(int),~np.ones_like(mask)):
        with pytest.raises(ValueError,match="actual common"):
            platform.apply_locked(frozen,DATE,primary,support,bad)


def test_heldout_scores_recomputed_from_paired_observations():
    from tools.downstream import wrf_reviewed_report as report
    record = dict(case="arm",qc="passed",paired=1,rmse_C=2.,rmse_m_s=1.)
    pair = dict(case="arm",qc="passed",station="A",obs_C=8.,wrf_C=10.,obs_m_s=3.,wrf_m_s=4.)
    report.check([record],[pair],"arm")
    with pytest.raises(ValueError,match="raw station"):
        report.check([record],[dict(pair,wrf_C=8.)],"arm")
    with pytest.raises(ValueError,match="duplicate"):
        report.check([record],[pair,pair],"arm")


def test_reviewed_delivery_cannot_be_replaced_by_trial_only_file(tmp_path):
    from netCDF4 import Dataset
    source = tmp_path / "reviewed_sst.nc"
    primary,secondary,mask = native()
    with Dataset(source,"w",format="NETCDF3_CLASSIC") as ds:
        for name,length in (("Time",1),("south_north",1),("west_east",2)):
            ds.createDimension(name,length)
        for key,value,units in (("XLAT",primary.lat.values,"degrees_north"),
                                ("XLONG",primary.lon.values,"degrees_east"),
                                ("SST",primary.values,"K")):
            field = ds.createVariable(key,"f4",("Time","south_north","west_east"))
            field[:] = value
            field.units = units
    original = source.read_bytes()
    frozen = reviewed.locked_decision()["decision"]
    decision = dict(frozen,cycle_utc=DATE.isoformat())
    targets = dict(trial=platform.predict(primary,secondary,decision["selected_share"]).values)
    reviewed.trial_artifact(tmp_path,targets,decision)
    assert source.read_bytes()==original
    with Dataset(tmp_path/"trial_only_sst.nc","r+") as ds:
        assert ds.default_delivery=="original_GFS"
        assert ds.role=="TRIAL_AVAILABLE_ONLY"
        assert ds["SST"][:].tolist()==[[291.,295.]]
        ds["XLONG"][0,0]=7.
    with pytest.raises(ValueError,match="coordinates"):
        reviewed.trial_artifact(tmp_path,targets,decision)


def test_2023_buoys_used_only_in_input_diagnostics():
    from tools.downstream import wrf_input_audit as inputs
    assert "h2023.nc" in inputs.NDBC and "h2022.nc" in history.NDBC
    grid=dict(XLAT=np.array([[0.,0.]]),XLONG=np.array([[1.,2.]]))
    assert inputs.nearest(grid,2.,0.) == (0,1,0.)
    assert inputs.nearest(grid,2.20,0.)[:2] == (0,1)
    assert inputs.nearest(grid,2.22,0.) is None


def test_history_inputs_and_new_cycles_are_disjoint():
    record = json.loads((reviewed.DOC/"platform_history.json").read_text(encoding="utf8"))
    days = set(record["gfs"])
    assert len(days)==23 and all(d.startswith("2022") for d in days)
    assert not days.intersection(history.TRIALS)
    assert len({r["key"] for r in record["inventory"] if r["key"] in history.SITES}) == 45
    assert "platform" in wrf_portable.SETUP.split("tar -xf /dev/vdc")[0]


def test_review_freeze_cannot_shift_a_late_observation_to_midnight():
    held = tuple(a.assign_coords(time=a.time + np.timedelta64(12, "h")) for a in group(True))
    frozen = platform.select(group(), held, DATE)
    issue = datetime(2022, 11, 9, 12, tzinfo=timezone.utc)
    for too_early in (issue - timedelta(minutes=1), issue):
        with pytest.raises(ValueError, match="future"):
            platform.apply_locked(frozen, too_early, *native())
    # The same frozen rule remains usable after the last independent observation.
    result, _ = platform.apply_locked(frozen, issue + timedelta(minutes=1), *native())
    assert result.tolist() == [[291., 295.]]


@pytest.mark.parametrize("change", ["reused_site", "reused_day", "future_day", "missing_time"])
def test_frozen_historical_partitions_are_checked_again_before_delivery(change):
    frozen = reviewed.locked_decision()["decision"]
    if change == "reused_site":
        frozen["selection_sites"][0] = frozen["confirmation_sites"][0]
    if change == "reused_day":
        frozen["selection_days"][-1] = frozen["confirmation_days"][0]
    if change == "future_day":
        frozen["selection_days"][-1] = "2025-01-01"
    if change == "missing_time":
        frozen["confirmation_days"][0] = "NaT"
    with pytest.raises(ValueError):
        platform.apply_locked(frozen, DATE, *native())
