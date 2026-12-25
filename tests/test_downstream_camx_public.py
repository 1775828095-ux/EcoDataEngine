"""Public CAMx package integrity and execution checks, independent of station scoring."""
import hashlib
import os
from pathlib import Path
import tarfile

import pandas as pd
import pytest

from tools.downstream import camx_aqs2016 as aqs, camx_probe_initial, camx_public as public, camx_setup as setup


def test_external_monitors_respect_gmt_qc_and_duplicates():
    row = {"State Code": "48", "County Code": "001", "Site Num": "0001", "POC": "1",
           "Parameter Code": "44201", "Date GMT": "2016-06-10", "Time GMT": "00:00",
           "Date Local": "2016-06-09", "Time Local": "18:00", "Qualifier": "", "Method Type": "FEM",
           "Datum": "NAD83", "Latitude": "30", "Longitude": "-97",
           "Units of Measure": "Parts per million", "Sample Measurement": "0.056"}
    dup = {**row, "Site Num": "0002"}
    data = aqs.clean(pd.DataFrame([row, dup, dup, {**row, "Time GMT": "01:00"},
                                  {**row, "POC": "2"}, {**row, "Qualifier": "X"},
                                  {**row, "Units of Measure": "ppb"}]))
    assert data.site.tolist() == ["48-001-0001"]
    assert data.observed_ppb.tolist() == [56.]
    previous = {**row, "Date GMT": "2016-06-09", "Time GMT": "23:00",
                "Sample Measurement": "0.011"}
    hours = pd.DataFrame([row, previous])
    assert aqs.clean(hours, aqs.START - aqs.HOUR).observed_ppb.tolist() == [11.]
    assert aqs.clean(hours).observed_ppb.tolist() == [56.]


def test_fixed_groups_hold_out_entire_cells_at_the_correct_hour():
    assert hashlib.sha256(aqs.PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == aqs.PLAN_SHA256
    now = pd.DataFrame({"site": list("abcde"), "row_0": 10, "col_0": [1, 1, 4, 4, 10],
                        "start_utc": aqs.START, "end_utc": aqs.START + aqs.HOUR,
                        "latitude": 30., "longitude": -97., "datum": "NAD83"})
    past = now.assign(start_utc=aqs.START - aqs.HOUR, end_utc=aqs.START)
    assigned = aqs.groups(now, past)
    assert {k: g.site.tolist() for k, g in assigned.items()} == {
        "development": ["a", "b"], "evaluation": ["c", "d"], "review": ["e"]}
    with pytest.raises(ValueError, match="interval"):
        aqs.groups(now, now)
    past.loc[0, "latitude"] += 1
    past.loc[3, "datum"] = "WGS84"
    current, previous, removed = aqs.split(now, past)
    assert removed == 2
    assert set(current.site) == set(previous.site) == set("bce")


def test_incomplete_simulation_never_reaches_observation_comparison(tmp_path):
    (tmp_path / "run.json").write_text('{"completed": false}', encoding="utf8")
    with pytest.raises(ValueError, match="completed"):
        aqs.compare(tmp_path, tmp_path / "no_data", tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_manifest_and_folder_mapping(tmp_path):
    packages = list(setup.files(tmp_path, True))
    cases = list(setup.files(tmp_path, False))
    assert len(packages) == 78 and len(cases) == 8
    assert sum(size for _, path, size, _ in cases if path.parent.name == "public740") == 3221116087
    assert all(len(sha) == 128 for _, _, _, sha in packages)
    assert all(len(sha) == 64 for _, _, _, sha in cases)
    assert setup.cygpath(tmp_path, "usr/bin/gfortran.exe") == tmp_path / "bin/gfortran.exe"
    assert setup.cygpath(tmp_path, "usr/include/netcdf.inc") == tmp_path / "usr/include/netcdf.inc"
    assert setup.cygpath(tmp_path, "usr/lib/libnetcdff.dll.a") == tmp_path / "lib/libnetcdff.dll.a"
    for name in ("../escape", "/usr/bin/a", "a/../../x", "D:/bad", "a\\..\\..\\x"):
        with pytest.raises(ValueError):
            setup.cygpath(tmp_path, name)


def test_corrupt_cache_and_changed_job_are_rejected(tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="size"):
        setup.verify(path, 4, "")
    with pytest.raises(ValueError, match="Checksum"):
        setup.verify(path, 5, hashlib.sha256(b"first").hexdigest())
    with pytest.raises(ValueError, match="noMPI"):
        public.control(path, 10, False)
    with pytest.raises(ValueError, match="run name"):
        public.run(tmp_path, "../previous", True)


def test_unsafe_archive_member_cannot_escape(tmp_path, monkeypatch):
    archive = tmp_path / "example.tgz"
    with tarfile.open(archive, "w:gz") as source:
        source.addfile(tarfile.TarInfo("../overwritten"))
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(setup, "files", lambda *_: [("", archive, archive.stat().st_size, checksum)])
    with pytest.raises(ValueError, match="Unsafe"):
        setup.unpack(tmp_path)
    assert not (tmp_path / "overwritten").exists()


def test_diagnostic_or_failed_run_never_counts(tmp_path):
    path = tmp_path / (public.PREFIX + "20160610.out")
    for log in ("model initialized", "Diagnostic Initialization Test Complete\nEND SIMULATION"):
        path.write_text(log, encoding="ascii")
        with pytest.raises(ValueError, match="completion"):
            public.audit(tmp_path, tmp_path, 10, True)


@pytest.mark.parametrize("headroom", [(4900, 8000), (8000, 4900)])
def test_memory_guard_checks_both_limits_before_start(tmp_path, monkeypatch, headroom):
    monkeypatch.setattr(public, "available_memory", lambda: headroom)
    with pytest.raises(MemoryError, match="5120 MiB"):
        public.execute(tmp_path / "unused.exe", tmp_path, {}, {}, watch=True)
    assert not (tmp_path / "stdout.log").exists()


@pytest.mark.skipif("CAMX_PUBLIC_DATA" not in os.environ, reason="optional 7.40 reference files")
def test_both_official_chemparam_tables_have_adapter_species():
    folder = Path(os.environ["CAMX_PUBLIC_DATA"]) / "public740/inputs"
    result = camx_probe_initial.chemistry(folder)
    assert result["gas"] == 98 and result["aerosol"] == 18
    assert result["same_order"] and result["differing_lines"] == [5, 6]


@pytest.mark.skipif("CAMX_PUBLIC_DATA" not in os.environ, reason="optional 7.40 reference files")
def test_public_job_and_output_metadata():
    root = Path(os.environ["CAMX_PUBLIC_DATA"])
    job = root / "public740/runfiles" / public.JOB
    first = public.control(job, 10, False)
    assert "2016,06,10,2400," in first and ".false." in first
    assert first.replace("2016,06,10,2400,", "2016,06,10,0100,") == public.control(job, 10, True)
    reduced = public.control(job, 10, True, master_only=True)
    assert "Number_of_Grids      = 1," in reduced
    assert ".12km." not in reduced and "Emiss_Grid(2" not in reduced
    assert "Emiss_Grid(1,4)" in reduced and "Point_Sources(3)" in reduced
    with pytest.raises(ValueError, match="Invalid run day"):
        public.control(job, 10, False, master_only=True)
    second = public.control(job, 11, False)
    assert "Restart          = .true." in second
    assert "../outputs/CAMx.v7.40.36.12.20160610.inst" in second
    sources = root / "public740/ptsrce"
    assert "Ignore_Emission_Dates  = .true." in first
    assert sorted(public.input_header(p)["first_TFLAG"][0]
                  for p in sources.glob("*20160610.nc")) == [2016159, 2016159, 2016163]
    ic = public.input_header(root / "public740/icbc/ic.36km.20160610.nc")
    assert ic["O3_units"] == "mol hr-1"
    for day in [10, 11]:
        for grid in [1, 2]:
            path = root / "reference740" / (public.PREFIX + f"201606{day}.avrg.grd{grid:02}.nc")
            assert len(public.read_ozone(path, day, grid, 24)) == 24
            with pytest.raises(ValueError, match="Wrong CAMx"):
                public.read_ozone(path, day, grid, 1)
