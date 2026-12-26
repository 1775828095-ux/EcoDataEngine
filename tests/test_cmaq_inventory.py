import csv
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.downstream import cmaq_inventory as audit


def test_no_download_when_server_ignores_range():
    response = SimpleNamespace(status_code=200)
    with pytest.raises(ValueError, match="Range"):
        audit.validate_response(response, "test", 900000, "s3", 4)


@pytest.mark.parametrize("etag,data", [("changed", b"CDF1"), ("s3", b"CDF")])
def test_reject_changed_or_truncated_data(etag, data):
    response = SimpleNamespace(status_code=206, raw=BytesIO(data), headers={
        "Content-Range": "bytes 0-3/900000", "ETag": etag})
    with pytest.raises(ValueError):
        audit.validate_response(response, "test", 900000, "s3", 4)


def test_invalid_day_and_truncated_global_attributes():
    with pytest.raises(ValueError):
        audit.decode_date(2018366)
    with pytest.raises(ValueError, match="Truncated"):
        audit.parse_head(b"CDF\x01" + bytes(10), 800000)


def test_inventory_does_not_count_error_backup_or_invalid_calendar_day():
    rows = [(k, 7, "s3") for k in ("METCRO3D_20180107.nc4", "METCRO3D_20180107.nc4.hdf_error_101",
                                   "NLDN_12km_60min_20180229.ioapi")]
    found = {r["family"]: r["unique"] for r in audit.coverage(rows)}
    assert (found["METCRO3D"], found["NLDN"]) == (1, 0)
    with pytest.raises(ValueError, match="Ambiguous"):
        list(audit.coverage(rows + rows[:1]))


def test_archived_window_metadata_and_failure_on_shifted_dates():
    source = (Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
              / "cmaq4/inventory_heads.csv")
    with source.open(encoding="utf8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["url"].startswith(audit.ANNUAL)]
    for row in rows:
        for key in ("records", "NCOLS", "NROWS", "NLAYS", "STIME", "TSTEP"):
            if row[key]:
                row[key] = int(row[key])
    audit.check_windows(rows)
    next(r for r in rows if "METCRO3D_20180715" in r["url"])["date"] = "2018-07-14"
    with pytest.raises(ValueError, match="20180715"):
        audit.check_windows(rows)
