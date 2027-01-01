"""Check control resolution and emission replacement without a native solver.

ECODATA_TEST_CAMX_CASE optionally adds the historical CAMx 7.40 case.
The temporary contract fixtures must never be used as model-run evidence.
"""
import io
import json
import os
from pathlib import Path
import zipfile

from netCDF4 import Dataset
import pytest

from ecodata.interface.camx_external_project import inspect
from ecodata.interface import camx_runner as runner

CONTROL = "native_platform_photolysis_5min_20261021/CAMx.in"
CHEM = "inputs/CAMx7.40.chemparam.CB6r5_CF3_COMPLX"
EMISS = "emiss/camx_area.area.POA_OP.20160610.36km.nc"
PROBE = "native_complx_emission_probe/B"
REGISTERED = os.getenv("ECODATA_TEST_CAMX_CASE")
CASES = ["fixture"] + (["archive"] if REGISTERED or (runner.CASE / CONTROL).is_file() else [])


def netcdf(path, species, initial=False):
    """Tiny CAMx-style arrays with real metadata, time flags and distinct species."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.setncatts(dict(NCOLS=2, NROWS=2, NLAYS=1, SDATE=2016162, STIME=0,
                          TSTEP=10000, NSTEPS=1, XORIG=0., YORIG=0., XCELL=36000.,
                          YCELL=36000., XCENT=-97., YCENT=40., P_ALP=33., P_BET=45.,
                          P_GAM=-97., CPROJ=2, GDTYP=2, IUTM=0, ISTAG=0, ITZON=0,
                          CAMx_NAME="INITIAL" if initial else "EMISSIONS"))
        ds.setncattr("VAR-LIST", "".join(f"{name:<16}" for name in species))
        for key, size in (("TSTEP", 1), ("LAY", 1), ("ROW", 2), ("COL", 2),
                          ("VAR", len(species)), ("DATE-TIME", 2)):
            ds.createDimension(key, size)
        for name, clock in (("TFLAG", 0), ("ETFLAG", 10000)):
            flags = ds.createVariable(name, "i4", ("TSTEP", "VAR", "DATE-TIME"))
            flags[0, :, :] = [[2016162, clock]] * len(species)
        for name, value in species.items():
            data = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            data.units = "ppmV" if initial else ("g/s" if name == "PEC" else "mol/s")
            data[:] = value


@pytest.fixture(params=CASES)
def case(request, tmp_path, monkeypatch):
    if request.param == "archive":
        if REGISTERED:
            monkeypatch.setattr(runner, "CASE", Path(REGISTERED))
        return runner.CASE
    root = tmp_path / "official"
    monkeypatch.setattr(runner, "CASE", root)
    netcdf(root / EMISS, {"NO": 1., "SO2": 2., "PEC": 3.})
    netcdf(root / "inputs/initial.nc", {"O3": .04}, initial=True)
    netcdf(root / PROBE / "emissions.CAMx7.40.nc", {"NO": 4., "PEC": 5.})
    (root / PROBE / "conversion_report.json").write_text(json.dumps(dict(
        target="CAMx-7.40", mechanism="CB6r5_CF3_COMPLX", species=["NO", "PEC"]
    )), encoding="ascii")
    (root / CHEM).write_text("CAMx Version |VERSION7.4\n", encoding="ascii")
    control = root / CONTROL
    control.parent.mkdir()
    lines = ["&CAMx_Control", "Start_Date_Hour = 2016,6,10,0,", "End_Date_Hour = 2016,6,10,5,",
             "Time_Zone = 0,", "Restart = .false.,", "Diagnostic_Error_Check = .false.,",
             "Number_of_Grids = 2,", "Number_of_Layers = 1,", "Master_Grid_Columns = 2,",
             "Master_Grid_Rows = 2,", "Gridded_Emissions = .true.,", "Point_Emissions = .false.,",
             "Output_Species_Names(22) = 'NO',", "Output_Species_Names(22) = 'PEC',",
             f"Chemistry_Parameters = '../{CHEM}',", "Initial_Conditions = '../inputs/initial.nc',",
             f"Emiss_Grid(1,1) = '../{EMISS}',", f"Emiss_Grid(2,1) = '../{EMISS}',"]
    # Only dependency presence is evaluated for these resources.
    keys = ["Photolysis_Rates", "Ozone_Column", "Boundary_Conditions"]
    keys += [f"{key}({g})" for g in (1, 2)
             for key in ("Surface_Grid", "Met3D_Grid", "Met2D_Grid", "Vdiff_Grid")]
    for i, key in enumerate(keys):
        path = f"inputs/dependency{i}.txt"
        (root / path).write_text(key, encoding="ascii")
        lines.append(f"{key} = '../{path}',")
    control.write_text("\n".join([*lines, "/", ""]), encoding="ascii")
    return root


def test_real_original_control_resolves_without_rewriting(case):
    path=case / CONTROL
    original=path.read_bytes();r=inspect(str(path))
    assert r['grids']==2 and r['minutes']==5 and r['inputs']
    assert r['duplicate_output_species_indexes']==['Output_Species_Names(22)']*2
    assert path.read_bytes()==original and not r['native_executed']

def test_unknown_command_rejected_not_executed(tmp_path):
    p=tmp_path/'CAMx.in';p.write_text(' &CAMx_Control\nrm -rf /\n /\n')
    with pytest.raises(ValueError,match='一行一个完整赋值'):inspect(str(p))

def test_unresolved_shell_variable_rejected(tmp_path):
    p=tmp_path/'CAMx.in';p.write_text(" &CAMx_Control\n Initial_Conditions = '$HOME/ic.nc',\n /\n")
    with pytest.raises(ValueError,match='不执行变量'):inspect(str(p))


def conversion_payload(mechanism=None):
    folder=runner.CASE / PROBE;out=io.BytesIO()
    report=json.loads((folder/'conversion_report.json').read_text())
    if mechanism:report['mechanism']=mechanism
    with zipfile.ZipFile(out,'w') as z:
        z.writestr('conversion_report.json',json.dumps(report));z.writestr('emissions.CAMx7.40.nc',(folder/'emissions.CAMx7.40.nc').read_bytes())
    return out.getvalue()


def test_actual_existing_two_species_only_update_preserves_complement(tmp_path,case):
    from ecodata.interface.camx_external_project import emission_subset
    path=case / CONTROL
    engineering=inspect(str(path));ref=case / EMISS
    original=runner.sha(ref)
    result=emission_subset(conversion_payload(),ref,engineering,tmp_path/'merged.nc')
    assert result['replaced_species']==['NO','PEC'] and result['preserved_variables'] and runner.sha(ref)==original


def test_different_mechanism_never_translates_species(case):
    from ecodata.interface.camx_external_project import emission_subset
    with pytest.raises(ValueError,match='不翻译物种'):
        emission_subset(conversion_payload('CB05'),case / EMISS,dict(inputs=[dict(key='Chemistry_Parameters',path=str(case / CHEM))]))
