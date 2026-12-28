"""Check old CAPTEX estimates with the same longer weather file, receptor order and restart controls."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

if __package__:
    from . import captex17 as main, captex8_timing as timing
else:
    import captex17 as main, captex8_timing as timing


def legacy_sky(source, target, event, arm):
    current = source.read_text("ascii").splitlines()
    prior = (main.original(event)/arm/"SURF.txt").read_text("ascii").splitlines()
    main.check_sky(source, event, arm)
    for i in range(11, len(prior)):
        if (i-10) % 6:
            fields = current[i].split()
            fields[3] = prior[i].split()[3]
            current[i] = " ".join(fields)
    target.write_text("\n".join(current)+"\n", encoding="ascii")


def run(ref, archive, base, output):
    for k in main.RELEASES:
        day, nxt, both = main.periods(k)
        sites, obs = main.old.receivers(archive, both)
        old = timing.pairs(k)
        for arm in timing.ARMS:
            original = base/f"run{k}"/arm/"first"
            test = output/f"run{k}"/arm
            test.mkdir(parents=True, exist_ok=False)
            for name in ["CMET.INP","CPUF.INP","GEO1KM.DAT"]+[f"U{code}.DAT" for code in day.upper]:
                shutil.copyfile(original/name, test/name)
            legacy_sky(original/"SURF.DAT",test/"SURF.DAT",k,arm)
            main.old.execute(ref,test,"calmet","CMET",main.met.CALMET_SHA,both)
            log = main.old.execute(ref,test,"calpuff","CPUF",main.old.native.ENGINE_HASH,day)
            main.mid.check_source(log,day)
            field = main.old.concentrations(log,len(sites),day)
            first_day = {key:value for key,value in obs.items() if key[1]+key[2]*main.HOUR <= day.end}
            df = pd.DataFrame(main.old.pairs(sites,first_day,field,day))
            df["start_utc"] = pd.to_datetime(df.start_utc,utc=True)
            df["station"] = df.station.astype(int)
            df = df.sort_values(timing.KEY).reset_index(drop=True)
            df = df.rename(columns={"measured_pg_m3":"observed","model_pg_m3":arm})
            keys = timing.KEY+["observed",arm]
            pd.testing.assert_frame_equal(df[keys],old[keys],check_exact=True)
            print(k,arm,len(df),flush=True)
            hashes = {name:main.sha(test/name) for name in
                      ("SURF.DAT","CMET.INP","CPUF.INP","CMET.DAT","CPUF.LST")}
            (test/"checked.json").write_text(json.dumps(dict(pairs=len(df),sha256=hashes)),encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ref","archive","base","output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
