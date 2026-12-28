"""Verify that CALPUFF read the actual meteorology by re-running its native debug trace."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import re
import subprocess

import numpy as np

if __package__:
    from . import captex5_native as native
else:
    import captex5_native as native


def logged(block, axis):
    match = re.search(axis + r"-component \(m/s\).*?Multiply all values by 10 \*\*\s*(-?\d+)\s+50 I\s+(-?\d+)",
                      block, re.S)
    if not match:
        raise ValueError("Missing first grid cell of native wind field")
    return int(match[2]) * 10.0**int(match[1])


def readback(folder, work):
    met = (folder/"ISCMET.DAT").read_bytes()
    if (work/"ISCMET.DAT").read_bytes() != met:
        raise ValueError("Diagnostic forcing mismatch")
    old, new = [(p/"CPUF.LST").read_text(encoding="latin1") for p in (folder, work)]
    np.testing.assert_array_equal(native.parse_output(old, 62), native.parse_output(new, 62))
    original, traced = [(p/"CPUF.CON").read_bytes() for p in (folder, work)]
    if traced.replace(b"! LDEBUG = T !", b"! LDEBUG = F !").replace(
            b"! NN2 =  13  !", b"! NN2 =  10  !") != original:
        raise ValueError("Unexpected binary difference beyond the two echoed control flags")
    periods = new.split("------ MET. FIELDS FOR DATE/TIME =")[1:]
    lines = met.decode("ascii").splitlines()[1:]
    if len(periods) != native.HOURS or len(lines) != native.HOURS:
        raise ValueError("Missing hour")
    for i, (block, line) in enumerate(zip(periods, lines)):
        date = datetime.strptime(block.split()[0], "%Y%j%H")
        temp = float(re.search(r"TEMPSS \(deg\. K\) =\s*(\S+)", block)[1])
        u, v = logged(block, "U"), logged(block, "V")
        bearing = float(line[8:17])
        speed = float(line[17:26])
        if (date != native.START + (i+1)*native.arl.HOUR or abs(temp-float(line[26:32])) > 0.0001
                or int(line[32:34]) != 4):
            raise ValueError("Unexpected temperature, time or stability")
        # RDISC applies the D-class power law to the midpoint of the configured 0..3000 m layer.
        ref = speed * (1500 / 10)**0.15
        angle = math.radians(bearing)
        np.testing.assert_allclose([u, v], [ref*math.sin(angle), ref*math.cos(angle)], atol=0.006, rtol=0)
        yield dict(end_utc=date.isoformat()+"Z", bearing_to=bearing, speed_ms=speed,
                   input_temp_k=float(line[26:32]), logged_temp_k=temp, level_u_ms=round(u, 3),
                   level_v_ms=round(v, 3))


def trace(folder, work):
    work.mkdir(exist_ok=False, parents=True)
    config = (folder/"CPUF.INP").read_text(encoding="ascii")
    config = config.replace("! LDEBUG = F !", "! LDEBUG = T !").replace("! NN2 =  10  !", "! NN2 =  13  !")
    (work/"CPUF.INP").write_text(config, encoding="ascii")
    (work/"ISCMET.DAT").write_bytes((folder/"ISCMET.DAT").read_bytes())
    exe = folder/"calpuff.exe"
    if native.arl.sha(exe.read_bytes()) != native.ENGINE_HASH:
        raise ValueError("Unrecognized solver")
    subprocess.run([str(exe.resolve()), "CPUF.INP"], cwd=work, check=True, timeout=60,
                   creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return list(readback(folder, work))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("solver", "debug", "evidence"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    rows = []
    for name in ("grid", "blend", "reviewed"):
        rows.extend(dict(case=name, **r) for r in trace(args.solver/name, args.debug/name))
    native.write_csv(args.evidence/"trace.csv", rows)
