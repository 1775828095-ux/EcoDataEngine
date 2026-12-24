"""Independent USGS inventories and network failures must never yield a partial winner."""
import csv
from datetime import timedelta
from io import BytesIO
import json
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import pytest

from tools.downstream import usgs_batch as batch
from tools.downstream import usgs_screening as screening
from tools.downstream.usgs_discharge import daily_group_url, normalize


HUC = "07020006"
SITES = ["05315000", "05316500"]
ZONE = HUC + "0101"
XY = [-95.2, 44.5]


def project(root, foreign=False):
    folder = root / "basins"
    folder.mkdir()
    with ZipFile(folder / (HUC + ".zip"), "w") as z:
        def save(name, rows):
            z.writestr(name, "meta\ncolumns\n" + "\n".join(rows))
        save("cha.key", [f"{i} ch_{i} {i + 100} lcha {ZONE} 5 m 1 {area} {area} out"
                         for i, area in [(1, 25900), (2, 26500)]])
        save("chandeg.con", [f"{i} ch_{i} 1 {area} 0 0 0 {i} {ZONE}"
                             for i, area in [(1, 25900), (2, 26500)]])
        name = ("in_" if foreign else "ps_") + ZONE
        save("recall.rec", [f"1 {name} 3 ps.dat"])
        save("recall.con", [f"1 {name} 1 0 0 0 0 1"])


def station(site):
    return dict(id="USGS-" + site, geometry=dict(type="Point", coordinates=XY), properties=dict(
        monitoring_location_number=site, monitoring_location_name="Synthetic", agency_code="USGS",
        hydrologic_unit_code=ZONE, drainage_area=100, site_type_code="ST", time_zone_abbreviation="CST"))


def daily(site, day):
    return dict(properties=dict(
        monitoring_location_id="USGS-" + site, parameter_code="00060", statistic_id="00003",
        time_series_id=site + "-daily", time=str(batch.START + timedelta(days=day)), unit_of_measure="ft^3/s",
        approval_status="Approved", value=3.5,
        qualifier=["ESTIMATED"] if site == SITES[0] and day >= 200 else []),
        geometry=dict(coordinates=XY))


def page(url, features):
    return dict(features=features, numberReturned=len(features), links=[dict(rel="self", href=url)])


def mock_api(monkeypatch, *, missing=None):
    urls = []

    def get(url, timeout):
        urls.append(url)
        if "monitoring-locations/items" in url:
            features = [station(s) for s in SITES]
        elif "time-series-metadata/items" in url:
            features = [dict(id=s + "-daily", properties=dict(
                monitoring_location_id="USGS-" + s, parameter_code="00060", statistic_id="00003",
                computation_period_identifier="Daily", unit_of_measure="ft^3/s", begin=None, end=None))
                for s in SITES]
        elif "daily/items" in url:
            names = parse_qs(urlsplit(url).query)["monitoring_location_id"][0].split(",")
            features = [daily(n[5:], d) for n in names for d in range(365)]
        elif "nwissite/" in url:
            s = url.rsplit("-", 1)[1]
            if s == missing:
                raise ValueError("Incomplete NLDI response")
            features = [dict(properties=dict(identifier="USGS-" + s, source="nwissite",
                                             comid=101 + SITES.index(s), reachcode=HUC + "000001"),
                             geometry=dict(type="Point", coordinates=XY))]
        else:
            comid = int(urlsplit(url).path.split("/")[-1])
            features = [dict(properties=dict(source="comid", comid=comid), geometry=dict(
                type="LineString", coordinates=[XY, [-95.1, 44.51]]))]
        return BytesIO(json.dumps(page(url, features)).encode())

    monkeypatch.setattr(batch, "urlopen", get)
    return urls


def test_complete_screen_uses_one_page_and_is_replayable(tmp_path, monkeypatch):
    project(tmp_path)
    urls = mock_api(monkeypatch)
    [result] = batch.run(tmp_path)
    assert result["status"] == "selected"
    cache = tmp_path / "usgs" / "batch"
    [winner] = csv.DictReader((cache / "selected.csv").read_text().splitlines())
    assert (winner["site"], winner["channel"], winner["eligible_days"]) == (SITES[1], "2", "365")
    assert [u for u in urls if "daily/items" in u] == [daily_group_url(SITES, batch.START, batch.END)]
    assert not (cache.parent / (SITES[0] + ".2019.csv")).exists()
    annual = cache.parent / (SITES[1] + ".2019.csv")
    assert len(annual.read_text().splitlines()) == 366
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    urls.clear()
    assert batch.run(tmp_path, offline=True) == [result]
    assert not urls and all(p.stat().st_mtime_ns == stamp for p, stamp in before.items())
    annual.write_text("changed")
    [retry] = batch.run(tmp_path, offline=True)
    assert retry["status"] == "pending" and annual.read_text() == "changed"
    assert len((cache / "selected.csv").read_text().splitlines()) == 1


def test_unresolved_rival_blocks_selection(tmp_path, monkeypatch):
    project(tmp_path)
    urls = mock_api(monkeypatch, missing=SITES[1])
    [result] = batch.run(tmp_path)
    assert result["status"] == "pending"
    assert not [u for u in urls if "daily/items" in u]
    assert not list((tmp_path / "usgs" / "batch").glob("*.selection.json"))


def test_external_inputs_and_pilots_are_never_selected(tmp_path, monkeypatch):
    project(tmp_path, foreign=True)
    pilot = tmp_path / "basins" / "07010207.zip"
    pilot.write_bytes(b"prior pilot")
    urls = mock_api(monkeypatch)
    outputs = batch.run(tmp_path)
    assert [r["status"] for r in outputs] == ["prior_pilot", "nonlocal_input"]
    assert not [u for u in urls if "daily/items" in u]
    assert pilot.read_bytes() == b"prior pilot"


def test_reject_partial_or_unexpected_daily_group():
    url = daily_group_url(SITES, batch.START, batch.END)
    raw = page(url, [daily(SITES[0], 0), daily("05000000", 1)])
    with pytest.raises(ValueError, match="Station"):
        normalize(raw, station(SITES[0]), SITES[0], batch.START, batch.END, requested=SITES)
    raw["links"].append(dict(rel="next", href=url))
    with pytest.raises(ValueError, match="Incomplete"):
        batch.complete_page(raw, url)
    with pytest.raises(ValueError):
        daily_group_url(SITES * 2, batch.START, batch.END)


def test_rank_by_eligibility_then_area_then_full_site_number():
    rows = [dict(status="qualified", eligible_days=220, area_difference_pct=d, site=s)
            for s, d in zip(["00222222", "00111111", "00000000"], [2, -2, 3])]
    assert batch.choose(rows)["site"] == "00111111"
    rows[-1]["eligible_days"] += 1
    assert batch.choose(rows)["site"] == "00000000"
    rows[0]["status"] = "pending"
    assert batch.choose(rows) is None


def test_spatial_screen_and_offline_missing_series_remain_pending(tmp_path, monkeypatch):
    project(tmp_path)
    urls = mock_api(monkeypatch)
    [screen] = batch.run(tmp_path, spatial_only=True)
    assert screen["status"] == "spatial"
    assert not [u for u in urls if "daily/items" in u]
    cache = tmp_path / "usgs" / "batch"
    assert len((cache / "spatial.csv").read_text().splitlines()) == 3
    [retry] = batch.run(tmp_path, offline=True)
    assert retry["status"] == "pending" and retry["reason"] == "incomplete_daily_screen"
    (cache / "series-0702-000.json").write_text("{}")
    [damaged] = batch.run(tmp_path, offline=True)
    assert damaged["status"] == "pending" and damaged["reason"].startswith("incomplete_inventory")
    assert not list(cache.glob("*.selection.json"))


def test_obey_usgs_retry_after_for_next_query(tmp_path, monkeypatch):
    attempts = []

    def rate_limit(url, timeout):
        attempts.append(url)
        raise HTTPError(url, 429, "rate limit", {"Retry-After": "60"}, None)

    monkeypatch.setattr(batch, "urlopen", rate_limit)
    monkeypatch.setattr(batch, "RETRY_AT", {})
    url = daily_group_url(SITES, batch.START, batch.END)
    with pytest.raises(HTTPError):
        batch.request(tmp_path / "daily.json", url, False)
    with pytest.raises(OSError, match="cooldown"):
        batch.request(tmp_path / "other.json", url, False)
    assert attempts == [url]
    assert not list(tmp_path.iterdir())


def test_refresh_preserves_other_frozen_basins(tmp_path):
    path = tmp_path / "selected.csv"
    fields = ("huc", "site")
    first = dict(huc="07020005", site="05304500")
    other = dict(huc=HUC, site=SITES[1])
    batch.report(path, [first], fields)
    batch.report(path, [other], fields, [HUC])
    assert list(csv.DictReader(path.read_text().splitlines())) == [first, other]
    batch.report(path, [], fields, [HUC])
    assert list(csv.DictReader(path.read_text().splitlines())) == [first]


def test_locked_order_and_roster_use_the_screened_reach(tmp_path, monkeypatch):
    project(tmp_path)
    mock_api(monkeypatch)
    batch.run(tmp_path)
    cache = tmp_path / "usgs" / "batch"
    [row] = screening.read_table(cache / "selected.csv")
    candidates = screening.read_table(cache / "candidates.csv")
    requests = tmp_path / "expand" / "requests" / (HUC + ".json")
    requests.parent.mkdir(parents=True)
    requests.write_text(json.dumps([[SITES[1], 102, 2]]))
    lock = dict(huc=HUC, site=SITES[1], comid=102, channel=2, order=1, eligible_days=365,
                requests_sha256=batch.digest(requests), rain_sha256="rain",
                archive_sha256=batch.digest(tmp_path / "basins" / (HUC + ".zip")),
                reach_sha256=batch.digest(cache.parent / (SITES[1] + ".2019.reach.json")))
    screening.check_lock(tmp_path, lock, row, candidates, "rain")
    with pytest.raises(ValueError, match="lock changed"):
        screening.check_lock(tmp_path, dict(lock, channel=1), row, candidates, "rain")
    candidates[0]["eligible_days"] = "365"
    with pytest.raises(ValueError, match="Candidate review changed"):
        screening.check_lock(tmp_path, lock, row, candidates, "rain")
