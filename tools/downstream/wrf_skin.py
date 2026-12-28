"""W23 process diagnostic. Reuse exact completed WPS inputs, rerun REAL and WRF."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from netCDF4 import Dataset

if __package__:
    from . import wrf_baseline as baseline
    from . import wrf_retro as retro
else:
    import wrf_baseline as baseline
    import wrf_retro as retro


def wps_seed(source):
    full = baseline.files(source)
    baseline.read_run(full)
    stages = baseline.STAGES[:3]
    keep = ("geo_em.d01.nc", "namelist.wps", "namelist.input", *baseline.MET)
    fields = {k: v for k, v in full.items() if k in keep or k.partition(".")[0] in stages}
    fields["exits.txt"] = b"".join(full["exits.txt"].splitlines(keepends=True)[:3])
    baseline.check_stages(fields, stages)
    return fields


def skin_config(raw):
    if raw.count(b"sst_update = 0,") != 1 or b"sst_skin" in raw.lower():
        raise ValueError("unexpected pre-existing SST options")
    return raw.replace(b"sst_update = 0,", b"sst_update = 0, sst_skin = 1,")


def seed(source, output):
    fields = wps_seed(source)
    fields["namelist.input"] = skin_config(fields["namelist.input"])
    with tarfile.open(output, "x", format=tarfile.GNU_FORMAT) as dest:
        for key, blob in fields.items():
            item = tarfile.TarInfo(key)
            item.size = len(blob)
            dest.addfile(item, io.BytesIO(blob))


def differences(left, right):
    with Dataset("base", memory=left) as a, Dataset("skin", memory=right) as b:
        if set(a.variables) != set(b.variables):
            raise ValueError("different variables")
        return sorted(k for k in a.variables if not np.array_equal(a[k][:], b[k][:]))


def verify(source, run, out):
    original, current = baseline.files(source), baseline.files(run)
    before = baseline.read_run(original)
    after = baseline.read_run(current)
    shared = wps_seed(source)
    config = skin_config(shared.pop("namelist.input"))
    exits = shared.pop("exits.txt")
    if (any(current[k] != v for k,v in shared.items()) or not current["exits.txt"].startswith(exits)
            or current["namelist.input"] != config):
        raise ValueError("WPS or controls changed")
    old = baseline.settings(original["namelist.output"])
    new = baseline.settings(current["namelist.output"])
    if old != dict(SST_UPDATE=0, SST_SKIN=0) or new != dict(SST_UPDATE=0, SST_SKIN=1):
        raise ValueError("unexpected effective physics")
    data = dict(scope="skin_physics_diagnostic_only", old=old, new=new,
                shared_wps_sha256={k: retro.digest(v) for k,v in sorted(shared.items())},
                real_changed_variables=differences(original["wrfinput_d01"], current["wrfinput_d01"]),
                boundary_changed_variables=differences(original["wrfbdy_d01"], current["wrfbdy_d01"]),
                end_max_abs={name: float(np.abs(before[-1][name] - after[-1][name]).max())
                             for name in ("SST", "TSK", "T2", "U10", "V10")})
    if data["boundary_changed_variables"]:
        raise ValueError("modified boundary")
    with out.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    for name, arguments in [("seed", ("source", "output")), ("verify", ("source", "run", "out"))]:
        sub = cmd.add_parser(name)
        for arg in arguments:
            sub.add_argument(arg, type=Path)
    options = vars(parser.parse_args())
    mode = options.pop("mode")
    (seed if mode == "seed" else verify)(**options)
