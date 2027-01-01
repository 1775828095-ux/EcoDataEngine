"""Regression checks for the preregistered NAM expansion."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "downstream"))
try:
    import nam_expand
    import swat_arms
    import swat_expand as batch
    import swat_policy
    import swat_results
    import swat_rollup
finally:
    sys.path.pop(0)


def test_ranges_are_contiguous_and_cover_archive(tmp_path):
    items = list(nam_expand.ranges())
    assert items[0][2] == 0 and items[-1][3] == nam_expand.ARCHIVE_SIZE
    assert all(a[3] == b[2] for a, b in zip(items, items[1:]))
    assert len(nam_expand.DIRECTORY.read_text().splitlines()) == 132
    f,h = nam_expand.files(tmp_path, (1,0,1,4))
    f.write_bytes(b"xyz")
    h.write_text(f"Content-Range: bytes 1-3/{nam_expand.ARCHIVE_SIZE}\n")
    assert nam_expand.valid(tmp_path, (1,0,1,4))
    assert not nam_expand.valid(tmp_path, (1,0,2,5))


def test_output_alias_requires_the_declared_reach(tmp_path):
    (tmp_path/"cha.key").write_text("h\nh\n3 main 1353\n4 main 1354\n")
    dest = tmp_path/"object.prt"
    orig = "h\nh\n1 sdc 3 tot fish_comid_1353.out\n"
    dest.write_text(orig)
    (tmp_path/"fish_comid_1353.out").touch()
    targets = [["05500000",1353,3],["05500001",1354,4]]
    swat_arms.request_channels(tmp_path, targets + targets)
    assert len(dest.read_text().splitlines()) == 4
    assert swat_results.discharge_path(tmp_path,1353,3).name == "fish_comid_1353.out"
    with pytest.raises(ValueError, match="ambiguous"):
        swat_results.discharge_path(tmp_path,1353,4)
    with pytest.raises(ValueError, match="mismatch"):
        swat_arms.request_channels(tmp_path, [("05500000",1353,4)])


def make_selection(work):
    h, site = "07020006", "05316500"
    cache = work/"usgs/batch"
    cache.mkdir(parents=True)
    (work/"basins").mkdir()
    (work/"expand.parquet").write_bytes(b"weather")
    meta = dict(huc8=h,station_id=site,comid=4136750,channel=420,year=2019,external_recalls=0,
                eligible_days=243,area_difference_pct=-.561,gauge_to_flowline_m=10.8,sha256={})
    for p in [work/"basins"/(h+".zip"),work/"usgs"/(site+".2019.csv")]:
        p.write_bytes(b"example")
        meta["sha256"][p.name] = batch.digest(p)
    (work/"usgs"/(site+".2019.reach.json")).write_text(json.dumps(meta))
    row = dict(huc=h,site=site,comid=4136750,channel=420)
    for src in ("spatial.csv","selected.csv"):
        with (cache/src).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    return row, meta


def test_replay_locks_geometry_before_scoring(tmp_path):
    r, m = make_selection(tmp_path)
    batch.ingest(tmp_path, spatial_only=True)
    assert not (tmp_path/"expand/locked").exists()
    batch.ingest(tmp_path)
    batch.ingest(tmp_path)
    assert batch.check_frozen(tmp_path,r["huc"]) == ("05316500",4136750,420)
    (tmp_path/"expand.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="Changed selection"):
        batch.check_frozen(tmp_path,r["huc"])
    assert batch.stage(tmp_path,r["huc"]) == "single"
    p = tmp_path/"swat"/r["huc"]
    p.mkdir(parents=True)
    (p/"single.json").write_text('{"success":false,"exit":2}')
    assert batch.stage(tmp_path,r["huc"]) == "failed"


@pytest.mark.parametrize(("key","invalid"), [
    ("year",2018), ("external_recalls",1), ("area_difference_pct",10.1),
    ("eligible_days",119), ("gauge_to_flowline_m",np.nan), ("channel",421)])
def test_routing_without_matching_observations_is_rejected(tmp_path, key, invalid):
    row, meta = make_selection(tmp_path)
    with pytest.raises(ValueError):
        batch.eligible(row,{**meta,key:invalid})
    with pytest.raises(ValueError,match="previously counted"):
        batch.row_binding({**row,"huc":"07020002"})


def test_spatial_pruning_keeps_exact_local_inputs(tmp_path):
    pytest.importorskip("pyarrow")
    source = tmp_path/"support.parquet"
    frame = pd.concat([pd.DataFrame(dict(station_id=str(i),time_utc=swat_policy.DATES,
                                       latitude=45.,longitude=lon,precipitation=5.+i))
                       for i,lon in enumerate([-94.,-93.8,-94.5,-93.25,-97.])])
    frame.to_parquet(source,index=False)
    p = tmp_path/"test.pcp"
    p.write_text("zone\nheader\n5 0 45 -94 100\n" + "".join(
        f"{d.year} {d.timetuple().tm_yday} 1\n" for d in swat_policy.DATES))
    full = swat_policy.local_inputs(p,*swat_policy.support(source))
    cut = swat_policy.local_inputs(p,*swat_policy.support(source,projects=tmp_path))
    pd.testing.assert_frame_equal(full[0],cut[0])
    np.testing.assert_array_equal(full[1],cut[1])
    assert full[2] == cut[2]


def test_unchanged_without_rain_support_is_visible():
    table = {
        "metrics": pd.DataFrame(dict(huc="07030003",arm=swat_rollup.ARMS,rmse=[5.,4.,5.,6.,5.])),
        "exposure":pd.DataFrame([dict(huc="07030003",zones=31,unsupported=31)]),
        "upstream_proxy":pd.DataFrame([dict(huc="07030003",with_reference=0)]),
    }
    row = swat_rollup.case_table(table).iloc[0]
    assert (row.delta_single,row.delta_fixed,row.delta_uniform,row.delta_candidate)==(0,1,0,-1)
    assert row.supported_zones==0 and row.upstream_support==0
    basins = swat_rollup.case_table(table).assign(site="X",exposure="unchanged")
    changes = swat_rollup.comparison_with_single(basins).iloc[0]
    assert (changes.class_delivered,changes.class_candidate,changes.class_fixed)==("tie","worse","better")
    table["upstream_proxy"]["with_reference"]=1
    with pytest.raises(ValueError,match="coverage"):
        swat_rollup.case_table(table)


def test_replay_rejects_reselected_channel(tmp_path):
    row,_ = make_selection(tmp_path)
    source = tmp_path/"usgs/batch"
    summary = tmp_path/"enrollment.csv"
    summary.write_text("huc,site,comid,channel,order\n07020006,05316500,4136750,421,1\n")
    with pytest.raises(ValueError,match="Roster"):
        batch.ingest(tmp_path,path=summary,requested=source/"spatial.csv")


def test_replay_verifies_the_observation_bytes_and_channel_ids(tmp_path):
    row, meta = make_selection(tmp_path)
    batch.ingest(tmp_path, spatial_only=True)
    roster = tmp_path/"usgs/batch/spatial.csv"
    output = tmp_path/"enrollment.csv"
    row.update(eligible_days=243, rain_sha256=batch.digest(tmp_path/"expand.parquet"),
               channels_sha256=batch.request_id(batch.targets(tmp_path,row["huc"])),
               archive_sha256=meta["sha256"][row["huc"]+".zip"],
               observations_sha256=meta["sha256"][row["site"]+".2019.csv"])
    def replay():
        with output.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        batch.ingest(tmp_path,path=output,requested=roster)
    correct = row["observations_sha256"]
    row["observations_sha256"] = "0"*64
    with pytest.raises(ValueError,match="changed"):
        replay()
    row["observations_sha256"] = correct
    replay()
    (tmp_path/"usgs"/(row["site"]+".2019.csv")).write_bytes(b"revised")
    with pytest.raises(ValueError,match="Changed selection"):
        batch.check_frozen(tmp_path,row["huc"])


def test_interrupted_expansion_is_not_a_completed_batch(tmp_path):
    with pytest.raises(RuntimeError,match="No locked cases"):
        batch.schedule(tmp_path,1,0)
    row,_ = make_selection(tmp_path)
    batch.ingest(tmp_path)
    (tmp_path/"swat"/row["huc"]/"single").mkdir(parents=True)
    with pytest.raises(RuntimeError,match="running_or_interrupted"):
        batch.schedule(tmp_path,1,0)


def test_input_improvement_and_missing_support_do_not_imply_flow_gains():
    table = {"differences":pd.DataFrame(dict(huc=["A","B"],site=["X","Y"],control="single",
                delta_rmse=[.02,0.],rmse_class=["worse","tie"],delta_abs_peak_error=0.,delta_abs_lag=0)),
             "upstream_proxy":pd.DataFrame(dict(huc=["A","B"],zone_days=[250,0],
                proxy_rmse_single=[1.,np.nan],proxy_rmse_delivered=[.9,np.nan]))}
    rows = swat_rollup.compare_inputs(table)
    assert rows.rain_class.to_list() == ["better","no_reference"]
    assert rows.rmse_class.to_list() == ["worse","tie"]
    table["upstream_proxy"].loc[1,"zone_days"] = 73
    with pytest.raises(ValueError,match="Proxy scores"):
        swat_rollup.compare_inputs(table)
