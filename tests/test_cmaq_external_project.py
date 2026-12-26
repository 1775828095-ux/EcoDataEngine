"""Synthetic control tests; scientific acceptance uses real native runs."""
import pytest
from ecodata.interface.cmaq_external_project import launcher_contract,instrument,inspect_manifest
from ecodata.interface.cmaq_external_project import griddesc_contract,physical_input_contract

def test_capture_excludes_process_secrets_and_keeps_only_explicit_model_keys(tmp_path):
    script='# setenv FAKE secret\nsetenv PATH arbitrary\nsetenv CTM_RUNLEN 000500\nsetenv S_CGRID $OUTDIR/x.nc\n  ( /usr/bin/time -p $BLD/$EXEC ) |& tee buff_${EXECUTION_ID}.txt'
    c=launcher_contract(script)
    assert set(c['keys'])=={'CTM_RUNLEN','S_CGRID'} and c['output_keys']==['S_CGRID']

def test_wrong_engine_never_runs_or_changes_version():
    with pytest.raises(ValueError,match='受控CMAQ'):inspect_manifest(dict(schema='ecodata.cmaq.local-project.v1',engine_sha256='wrong'))

def test_unknown_env_key_rejected_before_dependency_access():
    from ecodata.interface.cmaq_runner import PIN
    with pytest.raises(ValueError,match='非模型配置'):
        inspect_manifest(dict(schema='ecodata.cmaq.local-project.v1',engine_sha256=PIN,mechanism='cb6r5_ae7_aq_m3dry',environment={'LD_PRELOAD':'bad'}))

def test_unresolved_value_not_silently_substituted():
    from ecodata.interface.cmaq_runner import PIN
    with pytest.raises(ValueError,match='已解析'):
        inspect_manifest(dict(schema='ecodata.cmaq.local-project.v1',engine_sha256=PIN,mechanism='cb6r5_ae7_aq_m3dry',environment={'CTM_RUNLEN':'$NSTEPS'}))


def test_griddesc_selects_declared_grid_not_first_record():
    raw=b"' '\n'PROJ'\n2 33 45 -97 -97 40\n' '\n'A'\n'PROJ' 0 0 1000 1000 2 3 1\n'B'\n'PROJ' 10 20 2000 2000 4 5 1\n' '\n"
    assert griddesc_contract(raw,'B')['NCOLS']==4
    with pytest.raises(ValueError,match='GRID_NAME'):griddesc_contract(raw,'missing')



@pytest.fixture
def physical_files(tmp_path):
    """Small I/O API headers for the preflight contract only, never for CCTM."""
    from netCDF4 import Dataset

    grid = tmp_path / "GRIDDESC"
    grid.write_text(
        "' '\n'PROJ'\n2 33 45 -97 -97 40\n' '\n'TEST'\n"
        "'PROJ' 0 0 12000 12000 2 3 1\n' '\n", encoding="ascii"
    )
    env = dict(GRID_NAME="TEST", CTM_STDATE="2018182", CTM_STTIME="000000",
               CTM_RUNLEN="000500", N_EMIS_GR="0", N_EMIS_PT="1")
    inputs = {"GRIDDESC": {"path": str(grid)}}
    for key in ("MET_CRO_3D", "MET_CRO_2D", "MET_BDY_3D", "INIT_CONC_1", "BNDY_CONC_1",
                "STK_GRPS_001", "STK_EMIS_001"):
        path = tmp_path / (key + ".nc")
        inputs[key] = {"path": str(path)}
        point = key.startswith("STK_")
        times = [0] if key in ("INIT_CONC_1", "STK_GRPS_001") else [0, 10000]
        with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
            ds.setncatts(dict(GDTYP=2, P_ALP=33., P_BET=45., P_GAM=-97.,
                              XCENT=-97., YCENT=40., XORIG=0., YORIG=0.,
                              XCELL=12000., YCELL=12000., NCOLS=1 if point else 2,
                              NROWS=1 if point else 3, TSTEP=10000 if len(times)>1 else 0))
            if not point and key != "MET_CRO_2D":
                ds.setncatts(dict(NLAYS=2, VGTYP=7, VGTOP=5000., VGLVLS=[1., .6, 0.]))
            ds.createDimension("TSTEP", len(times))
            ds.createDimension("VAR", 1)
            ds.createDimension("DATE-TIME", 2)
            flags = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
            flags[:, 0, :] = [[2018182, clock] for clock in times]
    return env, inputs


def test_vertical_type_mismatch_requires_explicit_preservation(physical_files):
    from netCDF4 import Dataset
    from pathlib import Path

    env, inputs = physical_files
    changed = ("INIT_CONC_1", "BNDY_CONC_1")
    for key in changed:
        with Dataset(inputs[key]["path"], "r+") as ds:
            ds.VGTYP = 2
    before = {key: Path(inputs[key]["path"]).read_bytes() for key in changed}
    with pytest.raises(ValueError, match=r"INIT_CONC_1\.VGTYP"):
        physical_input_contract(env, inputs)
    result = physical_input_contract(env, inputs, preserve_original_vertical_headers=True)
    assert result["preserve_original_vertical_headers"] and not result["physical_equivalence_certified"]
    assert [(d["key"], d["attribute"], d["meteorology_value"], d["input_value"])
            for d in result["vertical_header_differences"]] == [(k, "VGTYP", 7, 2) for k in changed]
    assert all(Path(inputs[k]["path"]).read_bytes() == before[k] for k in changed)

    # Preserving type codes cannot authorize a different physical layer definition.
    with Dataset(inputs["BNDY_CONC_1"]["path"], "r+") as ds:
        ds.VGLVLS = [1., .4, 0.]
    with pytest.raises(ValueError, match=r"BNDY_CONC_1\.VGLVLS"):
        physical_input_contract(env, inputs, preserve_original_vertical_headers=True)


def test_each_required_point_stream_is_checked_before_reading(physical_files):
    env, inputs = physical_files
    baseline = physical_input_contract(env, inputs)
    assert not baseline["vertical_header_differences"]
    for key in ("STK_EMIS_001", "STK_GRPS_001"):
        assert key in baseline["active_input_keys"]
        missing = dict(inputs)
        del missing[key]
        with pytest.raises(ValueError, match="活动模块的必需输入缺失.*" + key):
            physical_input_contract(env, missing, preserve_original_vertical_headers=True)

def real_manifest():
    from pathlib import Path
    import json
    import os
    configured = os.getenv('ECODATA_TEST_CMAQ_MANIFEST')
    if configured:
        return json.loads(Path(configured).read_text(encoding='utf8'))
    path=Path(__file__).resolve().parents[3]/'CMAQ已有工程接入_20261101/platform_exported_project.json'
    if not path.is_file():pytest.skip('Local native acceptance evidence not installed')
    return json.loads(path.read_text(encoding='utf8'))


def test_actual_original_vertical_header_difference_is_never_silently_accepted():
    m=real_manifest()
    with pytest.raises(ValueError,match='INIT_CONC_1.VGTYP'):physical_input_contract(m['environment'],m['inputs'])
    r=physical_input_contract(m['environment'],m['inputs'],True)
    assert {i['key'] for i in r['vertical_header_differences']}=={'INIT_CONC_1','BNDY_CONC_1'}
    assert not r['physical_equivalence_certified'] and r['preserve_original_vertical_headers']


def test_declared_active_point_stream_cannot_be_missing():
    m=real_manifest();inputs=dict(m['inputs']);del inputs['STK_EMIS_001']
    with pytest.raises(ValueError,match='活动模块的必需输入缺失'):physical_input_contract(m['environment'],inputs,True)


def test_preflight_without_local_cmaq_launcher(monkeypatch, tmp_path):
    from ecodata.interface import cmaq_runner as runner
    monkeypatch.setattr(runner, 'CASE', tmp_path)
    manifest = dict(schema='ecodata.cmaq.local-project.v1', engine_sha256=runner.PIN,
                    mechanism='cb6r5_ae7_aq_m3dry')
    for env in (None, {'LD_PRELOAD': 'bad'}, {'bad key': '1'}):
        with pytest.raises(ValueError, match='非模型配置'):
            inspect_manifest(dict(manifest, environment=env))
    for value in ('000500\r', '$NSTEPS'):
        with pytest.raises(ValueError, match='已解析'):
            inspect_manifest(dict(manifest, environment={'CTM_RUNLEN': value}))
    with pytest.raises(ValueError, match='run.csh'):
        inspect_manifest(dict(manifest, environment={'CTM_RUNLEN': '000500'}))
    launcher = tmp_path / 'native_platform_01/run.csh'
    launcher.parent.mkdir()
    launcher.write_text('setenv CTM_RUNLEN 000500\n', encoding='utf8')
    with pytest.raises(ValueError, match='非模型配置'):
        inspect_manifest(dict(manifest, environment={'UNKNOWN': '000500'}))


def test_output_names_are_limited_to_allowed_model_keys():
    contract = launcher_contract('setenv PATH $OUTDIR/bin\nsetenv S_CGRID $OUTDIR/out.nc')
    assert contract == {'keys': ['S_CGRID'], 'output_keys': ['S_CGRID']}
