"""Keep engineering writeback distinct from a reviewed WRF forecast trial."""
import io
import tarfile

import pytest

np = pytest.importorskip("numpy")
nc = pytest.importorskip("netCDF4")
from tools.downstream import wrf_baseline as baseline
from tools.downstream import wrf_retro as retro


def initial(path, sst=(290, 293, 280, 270), tsk=291):
    with nc.Dataset(path, "w") as ds:
        for key, size in (("Time", 1), ("south_north", 1), ("west_east", 4)):
            ds.createDimension(key, size)
        for key, data in {"SST": sst, "TSK": [tsk] * 4, "LANDMASK": [0, 1, 0, 0],
                          "LAKEMASK": [0, 0, 1, 0], "SEAICE": [0, 0, 0, .5]}.items():
            var = ds.createVariable(key, "f4", ("Time", "south_north", "west_east"))
            var.units = "K" if key in ("SST", "TSK") else ""
            var[:] = np.array(data).reshape(1, 1, 4)
    return path.read_bytes()


def test_only_ice_free_ocean_sst_may_change(tmp_path):
    a = initial(tmp_path/"a")
    b = initial(tmp_path/"b", (292, 293, 280, 270))
    _, _, changed, stats = retro.audit_update(a, b)
    assert changed.tolist() == [[True, False, False, False]]
    assert stats["eligible"] == stats["changed"] == 1
    for index in (1, 2, 3):
        data = [292, 293, 280, 270]
        data[index] += 1
        with pytest.raises(ValueError, match="outside"):
            retro.audit_update(a, initial(tmp_path/"bad", data))
    with pytest.raises(ValueError, match="non-SST"):
        retro.audit_update(a, initial(tmp_path/"bad", tsk=292))
    with pytest.raises(ValueError, match="missing update"):
        retro.audit_update(a, a)


def test_solver_arm_cannot_reuse_other_logs(tmp_path):
    tar = tmp_path/"results.tar"
    with tarfile.open(tar, "w") as run:
        for path, blob in (("fixed/exits.txt", b"wrf.exe 0\n"), ("replacement/exits.txt", b"wrf.exe 0\n"),
                           ("replacement/wrf.error.log", b"SUCCESS COMPLETE WRF"),
                           ("fixed/nested/wrf.out.log", b"SUCCESS COMPLETE WRF")):
            item = tarfile.TarInfo(path)
            item.size = len(blob)
            run.addfile(item, io.BytesIO(blob))
    baseline.check_stages(baseline.files(tar, "replacement"), ("wrf",))
    with pytest.raises(ValueError, match="completion marker"):
        baseline.check_stages(baseline.files(tar, "fixed"), ("wrf",))


def test_same_station_time_cell_and_observation():
    row = dict(station="site", qc="passed", wrf_utc="03 UTC", obs_utc="02:57 UTC",
               row=1, col=0, obs_C=10.0, obs_m_s=4.0)
    retro.same_pairs([row], [dict(row, wrf_C=12.)])
    for bad in ([], [dict(row, col=1)], [dict(row, obs_C=11.)], [dict(row, qc="blank")]):
        with pytest.raises(ValueError, match="match changed"):
            retro.same_pairs([row], bad)


def test_solver_must_read_updated_sst_and_retain_masks():
    zeros = np.zeros((1, 2))
    base = {k: zeros for k in ("LANDMASK", "LAKEMASK", "SEAICE", "XLAT", "XLONG", "TSK", "T2", "U10", "V10")}
    base["SST"] = zeros + 290
    changed = dict(base, SST=base["SST"] + [1, 0])
    support = np.array([[True, False]])
    assert retro.response(changed, changed, base, support)["changed_sst"] == 1
    with pytest.raises(ValueError, match="retained"):
        retro.response(changed, base, base, support)
    with pytest.raises(ValueError, match="mask"):
        retro.response(changed, dict(changed, SEAICE=zeros + .1), base, support)
    with pytest.raises(ValueError, match="support"):
        retro.response(changed, dict(changed, SST=zeros + 291), base, support)


def test_physics_switches_are_separate_and_require_original_controls():
    from tools.downstream import wrf_skin as skin
    from tools.downstream import wrf_update as update

    config = b" input_from_file = .true.,\n sst_update = 0,\n"
    updated = update.update_config(config)
    skinned = skin.skin_config(config)
    assert b"sst_update = 1," in updated and b"sst_skin" not in updated
    assert b"auxinput4_interval = 180" in updated
    assert b"sst_skin = 1," in skinned and b"auxinput4" not in skinned
    assert baseline.settings(b" SST_UPDATE=0  ,\n SST_SKIN=1    ,\n") == {"SST_UPDATE": 0, "SST_SKIN": 1}
    for invalid in (updated, skinned, config * 2):
        with pytest.raises(ValueError):
            update.update_config(invalid)
        with pytest.raises(ValueError):
            skin.skin_config(invalid)


def test_metgrid_diagnostic_preserves_skin_temperature_and_input(tmp_path):
    from tools.downstream import wrf_update as update

    original = tmp_path/"source.nc"
    target = tmp_path/"post_metgrid.nc"
    with nc.Dataset(original, "w") as ds:
        for name, n in (("Time", 1), ("south_north", 1), ("west_east", 2)):
            ds.createDimension(name, n)
        temp = ds.createVariable("SKINTEMP", "f4", ("Time", "south_north", "west_east"))
        temp.units = "K"
        temp[:] = [[[285, 289]]]
    raw = original.read_bytes()
    update.add_sst(target, raw, np.array([[290., 301.]]), np.array([[True, False]]))
    assert raw == original.read_bytes()
    assert update.compare_fields(raw, target.read_bytes()) == ["SST"]
    with nc.Dataset(target) as ds:
        assert ds.FLAG_SST == 1
        assert ds["SST"][:].tolist() == [[[290, 289]]]
    with pytest.raises(ValueError, match="independent SST"):
        update.add_sst(tmp_path/"dup.nc", target.read_bytes(), None, None)


def test_portable_requires_matching_gfs_and_rejects_drive_options(tmp_path):
    import json
    from tools.downstream import wrf_portable as portable

    assert portable.disk(tmp_path/"base", "qcow2", True)[-1].endswith("readonly=on")
    with pytest.raises(ValueError, match="comma"):
        portable.disk("unsafe,format=raw")
    prefix = tmp_path/"gfs.t00z.pgrb2.0p25.f000"
    info = dict(url="https://example.invalid/gfs.20230331/00/test", lead_hours=0,
                selected_sha256="invalid", records=[None] * 171)
    (tmp_path/(prefix.name + ".json")).write_text(json.dumps(info), encoding="utf8")
    (tmp_path/(prefix.name + ".wps.grib2")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        portable.seed(tmp_path/"bad.tar", tmp_path, "single")


def test_portable_overlay_has_one_init_and_cpio_trailer():
    import gzip
    from tools.downstream import wrf_portable as portable

    data = gzip.decompress(portable.overlay([("wrf-init", portable.BOOT)]))
    assert len(data) % 512 == 0
    assert data.startswith(b"070701")
    assert data.count(b"wrf-init\0") == 1 and b"TRAILER!!!\0" in data


def test_portable_update_rejects_unexpected_archive_members(tmp_path):
    from tools.downstream import wrf_portable as portable

    for index, key in enumerate(("../escape", "single/mislabelled.nc", "fixed/namelist.input")):
        with tarfile.open(tmp_path/"seed.tar", "w") as src:
            entry = tarfile.TarInfo(key)
            if key == "fixed/namelist.input":
                entry.type = tarfile.SYMTYPE
            src.addfile(entry)
        with pytest.raises(ValueError, match="archive member"):
            portable.seed(tmp_path/f"refused{index}.tar", tmp_path, "update")
