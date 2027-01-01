"""CAMx file checks. Synthetic fixtures never count toward native simulations."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj
import pytest
import xarray as xr

from tools.downstream import camx_extract as ex, camx_ozone as oz

START = pd.Timestamp("2019-05-15T06:00Z")
CASE = "TX19-0515"


def station():
    return pd.DataFrame([dict(site="TX-001-0001", latitude=30., longitude=-97., datum="NAD83")])


def average():
    ds = xr.Dataset(attrs=dict(
        CAMx_NAME="AVERAGE", FILEDESC="AVERAGE", GDNAM="CAMx v7.20", CHEMISTRY="CB6r5",
        ITZON=6, SDATE=2019135, STIME=0, NSTEPS=24, TSTEP=10000,
        NCOLS=4, NROWS=3, NLAYS=2, GRID_ID=1, CPROJ=2, GDTYP=2, P_ALP=33., P_BET=45.,
        P_GAM=-97., XCENT=-97., YCENT=30., XORIG=-25000., YORIG=-15000., XCELL=10000., YCELL=10000.))
    proj = Proj(proj="lcc", lat_1=33., lat_2=45., lon_0=-97., lat_0=30., R=6370000)
    lon, lat = proj(*np.meshgrid(np.arange(-2, 2) * 10000., np.arange(-1, 2) * 10000.), inverse=True)
    ds["longitude"] = ("ROW", "COL"), lon
    ds["latitude"] = ("ROW", "COL"), lat
    ds["layer"] = ("LAY",), [1, 2]
    for i, name in enumerate(["TFLAG", "ETFLAG"]):
        flags = [[2019135, 10000 * h] for h in range(i, 24 + i)]
        ds[name] = ("TSTEP", "VAR", "DATE-TIME"), np.repeat(np.array(flags)[:, None], 2, axis=1)
    data = np.zeros((24, 2, 3, 4))
    data[:, 0, 1, 2] = np.arange(24) * .001
    ds["O3"] = ("TSTEP", "LAY", "ROW", "COL"), data, {"units": "ppmv"}
    return ds


def test_extract_to_compare(tmp_path):
    cohort = tmp_path / "holdout" / f"{CASE}.csv"
    cohort.parent.mkdir()
    hours = pd.date_range(START, periods=24, freq="h")
    pd.concat([station()] * 24).assign(role="holdout", start_utc=hours,
        end_utc=hours + oz.ONE_HOUR, o3_ppb=range(24)).to_csv(cohort, index=False)
    manifest = {"cases": [{"case": CASE, "hours": 24, "proposed_start_utc": START.isoformat()}],
                "files": {f"holdout/{CASE}.csv": oz.digest(cohort)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    paths = {m: tmp_path / f"{m}.nc" for m in oz.METHODS}
    for i, path in enumerate(paths.values()):
        ds = average()
        ds.O3.values[:] += i * .001
        ds.to_netcdf(path, engine="scipy")
    out = tmp_path / "results"
    ex.extract(tmp_path, CASE, paths, out)
    assert pd.read_csv(out / "cells.csv").loc[0, ["row_0", "col_0", "model_layer"]].tolist() == [1, 2, 1]
    oz.compare(tmp_path, CASE, out / "model.csv", tmp_path / "comparison")
    scores = pd.read_csv(tmp_path / "comparison/numerical_only.csv").set_index("method")
    assert scores.loc["original", "rmse_ppb"] == pytest.approx(0.)
    assert scores.loc["approved", "rmse_ppb"] == pytest.approx(2.)
    average().assign_attrs(GRID_ID=2).to_netcdf(paths["fixed"], engine="scipy")
    with pytest.raises(ValueError, match="Different CAMx"):
        ex.extract(tmp_path, CASE, paths, tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()
    cohort.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="Changed observation"):
        ex.extract(tmp_path, CASE, paths, tmp_path / "modified")


@pytest.mark.parametrize("problem", ["instant", "point", "layer", "mass", "time", "gap", "missing",
                                     "outside", "wrong_grid", "bad_zone", "shift", "flags"])
def test_invalid_file_rejected(tmp_path, problem):
    ds, sites = average(), station()
    if problem == "instant":
        ds.attrs["CAMx_NAME"] = "INSTANT"
    elif problem == "point":
        ds.O3.attrs["cell_methods"] = "time: point"
    elif problem == "layer":
        ds.layer.values[:] = [2, 1]
    elif problem == "mass":
        ds.O3.attrs["units"] = "micrograms m-3"
    elif problem == "time":
        ds.ETFLAG.values[0] = ds.TFLAG.values[0]
    elif problem == "gap":
        ds.TFLAG.values[7] = ds.TFLAG.values[8]
    elif problem == "missing":
        ds.O3.values[5, 0, 1, 2] = np.nan
    elif problem == "outside":
        sites.longitude = -98.
    elif problem == "wrong_grid":
        ds.attrs["XORIG"] += 10000.
    elif problem == "bad_zone":
        del ds.attrs["ITZON"]
    elif problem == "shift":
        ds.attrs["ITZON"] = 5
    elif problem == "flags":
        ds.TFLAG.values[4, 1] = ds.TFLAG.values[0, 0]
    ds.to_netcdf(tmp_path / "test.nc", engine="scipy")
    with pytest.raises(ValueError):
        ex.sample(tmp_path / "test.nc", sites, START)


@pytest.mark.skipif("CAMX_TEST_DATA" not in os.environ, reason="optional local CAMx 7.40 archive and AQS files")
def test_official_output_separate_from_2019():
    root = Path(os.environ["CAMX_TEST_DATA"])
    path = root / "CAMx.v7.40.36.12.20160611.avrg.grd01.nc"
    assert oz.digest(path) == "f080bb8c42c46674552d87403831bb840113f55d3ecef878b8b64537f9a0b90b"
    for case, n in [("TX19-0515", 6), ("TX19-0712", 8), ("TX19-0907", 1)]:
        cohort, start = oz.frozen_holdout(root / "frozen", case)
        sites = ex.stations(cohort, start)
        assert len(sites) == n
        with pytest.raises(ValueError, match="frozen UTC window"):
            ex.sample(path, sites, start)
    # Check the external reference file using its own date and an independent probe.
    probe = station().assign(longitude=-97.1)
    data, cells, grid, unit = ex.sample(path, probe, pd.Timestamp("2016-06-11T00:00Z"))
    assert grid["version"] == "CAMx v7.40" and unit == "ppmv"
    assert cells.loc[0, ["row_0", "col_0"]].tolist() == [21, 70]
    assert len(data) == 24
    np.testing.assert_allclose(data.o3_ppb.iloc[[0, 23]], [38.76661882, 21.36507444])
