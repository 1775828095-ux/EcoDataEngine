"""Reproduce the first-release short run and the second-release restart control."""
import argparse
from copy import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

if __package__:
    from . import captex17 as main, captex8_timing as timing
else:
    import captex17 as main, captex8_timing as timing


def short(proof, extended, dest):
    combined = None
    key = timing.KEY+["measured_pg_m3"]
    for arm in timing.ARMS:
        current = pd.read_csv(proof/arm/"paired.csv",converters={"measured_pg_m3":float, "model_pg_m3":float})
        original = pd.read_csv(main.ROOT/"captex6"/arm/"paired.csv",converters={"measured_pg_m3":float, "model_pg_m3":float})
        longer = pd.read_csv(extended/f"{arm}.csv",converters={"measured_pg_m3":float, "model_pg_m3":float})
        pd.testing.assert_frame_equal(current[key],original[key],check_exact=True)
        pairs = current.merge(longer,on=key,validate="one_to_one")
        if len(pairs)!=len(current) or not pairs.model_pg_m3_x.equals(pairs.model_pg_m3_y):
            raise ValueError("Short and extended concentration outputs differ")
        if combined is None:
            combined = current[key].copy()
        else:
            pd.testing.assert_frame_equal(combined[key],current[key],check_exact=True)
        combined[arm] = current.model_pg_m3
    combined.to_csv(dest/"short.csv",index=False,lineterminator="\n")
    shutil.copyfile(proof/"receipt.json",dest/"short.json")


def pilot(ref, previous, root, dest):
    day, _, _ = main.periods(2)
    receptors = len(timing.pairs(2).station.unique())
    full = main.old.concentrations((previous/"CPUF.LST").read_text("latin1"),receptors,day)
    parts, logs = [], []
    for phase in (1,2):
        folder = root/str(phase)
        folder.mkdir(parents=True,exist_ok=False)
        text = (previous/"CPUF.INP").read_text("ascii")
        shutil.copyfile(previous/"CMET.DAT",folder/"CMET.DAT")
        step = copy(day)
        step.start = day.start+(phase-1)*12*main.HOUR
        step.end = step.start+12*main.HOUR
        if phase == 1:
            text = main.met.edit(main.restart_control(text,None),dict(IRLG=12,NRESPD=12))
        else:
            shutil.copyfile(root/"1/CONT.DAT",folder/"CONT.DAT")
            text = main.met.edit(main.restart_control(text,step),dict(IRLG=12))
        (folder/"CPUF.INP").write_text(text,encoding="ascii")
        log = main.old.execute(ref,folder,"calpuff","CPUF",main.old.native.ENGINE_HASH,step)
        if phase == 1:
            if f"Restart file written at period:  {step.end:%Y%j%H}" not in log:
                raise ValueError("Restart timestamp differs")
        else:
            main.check_restart(log,step,hours=12)
        parts.append(main.old.concentrations(log,receptors,step,hours=12))
        logs.append({k:main.sha(folder/k) for k in ("CPUF.INP","CPUF.LST","CMET.DAT","CONT.DAT")})
    if (logs[0]["CONT.DAT"] != logs[1]["CONT.DAT"] or logs[0]["CMET.DAT"] != logs[1]["CMET.DAT"]
            or not np.array_equal(np.vstack(parts),full)):
        raise ValueError("Restart is not equivalent to uninterrupted integration")
    result = dict(event=2,arm="grid",hours=24,receptors=receptors,matched=int(full.size),
                  max_delta=0,source=main.sha(previous/"CPUF.LST"),parts=logs)
    (dest/"pilot.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ref","previous","root","proof","extended","dest"):
        parser.add_argument(key,type=Path)
    a = parser.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    short(a.proof,a.extended,a.dest)
    pilot(a.ref,a.previous,a.root,a.dest)
