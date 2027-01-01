"""CAMx INITIAL contract regressions, independent of native solver availability."""
from datetime import datetime
import os
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pytest

from ecodata.interface.camx_external_project import require_verified_ozone
from ecodata.interface.camx_initial_contract import inspect_ozone


@pytest.fixture
def initial(tmp_path):
    path = tmp_path / "ic.nc"
    with Dataset(path, "w") as ds:
        ds.setncatts(dict(CAMx_NAME="INITIAL ", ITZON=6, SDATE=2016366, STIME=230000,
                         TSTEP=60000, NROWS=1, NCOLS=1, NLAYS=1))
        for name in ("TSTEP", "VAR", "DATE-TIME", "LAY", "ROW", "COL"):
            ds.createDimension(name, 2 if name in ("VAR", "DATE-TIME") else 1)
        for flag, pair in (("TFLAG", [2016366, 230000]), ("ETFLAG", [2017001, 50000])):
            ds.createVariable(flag, "i4", ("TSTEP", "VAR", "DATE-TIME"))[:] = [[pair, pair]]
        o3 = ds.createVariable("O3", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        o3.units = "ppm"
        o3[:] = .03
    return path


LOCAL = datetime(2016, 12, 31, 23)


def test_instant_crosses_year_and_hourly_data_cannot_replace_it(initial):
    check = inspect_ozone(initial, LOCAL, 6)
    assert check["snapshot_utc"] == "2017-01-01T05:00:00+00:00"
    assert check["record_end_utc"] == "2017-01-01T11:00:00+00:00"
    assert check["allow_ozone_change"] and not check["hourly_mean_is_initial"]
    require_verified_ozone({"initial_ozone": check})
    assert not inspect_ozone(initial, LOCAL, 0)["allow_ozone_change"]
    assert not inspect_ozone(initial, LOCAL.replace(hour=22), 6)["allow_ozone_change"]


@pytest.mark.parametrize("error", ["units", "zone", "negative", "missing", "mixed", "julian", "clock", "step", "grid"])
def test_unverified_ozone_cannot_replace_original(initial, error):
    with Dataset(initial, "r+") as ds:
        if error == "units":
            ds["O3"].units = "mol hr-1"
        elif error == "zone":
            ds.delncattr("ITZON")
        elif error == "negative":
            ds["O3"][:] = -.1
        elif error == "missing":
            ds["O3"][:] = np.nan
        elif error == "mixed":
            ds["ETFLAG"][0, 1, 1] = 0
        elif error == "julian":
            ds["ETFLAG"][0, :, 0] = 2017366
        elif error == "clock":
            ds["ETFLAG"][0, :, 1] = 46000
        elif error == "step":
            ds.TSTEP = 10000
        elif error == "grid":
            ds.setncatts(dict(GDTYP=2, CPROJ=2, XCENT=-97., YCENT=40., P_GAM=-97., P_ALP=33.,
                              P_BET=45., XORIG=-500., YORIG=-500., XCELL=1000., YCELL=1000.))
            ds.createVariable("latitude", "f8", ("ROW", "COL"))[:] = 40.
            ds.createVariable("longitude", "f8", ("ROW", "COL"))[:] = -95.
    content = initial.read_bytes()
    result = inspect_ozone(initial, LOCAL, 6)
    assert not result["allow_ozone_change"] and result["issues"]
    if error == "grid":
        assert result["conflicting_grid_cells"] == 1
    with pytest.raises(ValueError, match="O3 replacement blocked"):
        require_verified_ozone({"initial_ozone": result})
    assert content == initial.read_bytes()


def test_legacy_does_not_get_automatic_authorization(tmp_path):
    native = tmp_path / "initial.bin"
    native.write_bytes(b"unrecognized")
    assert not inspect_ozone(native, LOCAL, 6)["allow_ozone_change"]


def test_2016_initial_mass_and_held_hour(tmp_path):
    from tools.downstream.camx_initial_audit import audit

    if not os.environ.get("CAMX_PUBLIC_DATA"):
        pytest.skip("optional 7.40 master05 baseline")
    run = Path(os.environ["CAMX_PUBLIC_DATA"]) / "public740/runs/master05"
    if not (run / "predefined/scope.json").is_file():
        pytest.skip("optional 7.40 master05 AQS split")
    output = tmp_path / "audit"
    result = audit(run, output)
    assert result["initial"]["conflicting_grid_cells"] == 14220
    assert not result["initial"]["allow_ozone_change"]
    assert not result["candidate_created"] and not result["producer_unit_confirmed"]
    assert result["station_windows"]["evaluation"]["sites"] == 237
    assert result["native_start_mol"] == 2.9733e11
    assert result["calculated_start_mol"] == pytest.approx(2.9733305893e11, rel=1e-8)
    with Dataset(output / "solver_ozone.nc") as ds:
        assert ds["O3_as_read"].cell_methods == "time: point"
        assert ds["O3_as_read"].shape == (20, 91, 158)
        assert "CAMx_NAME" not in ds.ncattrs()
