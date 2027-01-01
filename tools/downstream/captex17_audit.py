"""Rebuild all 48-hour CAPTEX statistics from checked native logs and the original DATEM archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import captex17 as main, captex8_timing as timing
else:
    import captex17 as main, captex8_timing as timing


def verified(case, files):
    for name, digest in files.items():
        if main.sha(case/name) != digest:
            raise ValueError(f"File changed after native run: {name}")


def check_receipt(path, event, sites, day, both):
    info = json.loads(path.read_bytes())
    if (info["release"] != event or info["hours"] != 48 or info["observations"] != day.sha
            or info["nominal_kg"] != day.kg or info["end"] != both.end.isoformat()+"Z"
            or info["starts"] != day.actual.isoformat()+"Z"
            or list(info["sites"].items()) != [(s,list(coords)) for s,coords in sites.items()]
            or set(info["awrf"]) != {(day.start+i*main.HOUR).isoformat()+"Z" for i in range(49)}
            or [r["name"] for r in info["runs"]] != timing.ARMS):
        raise ValueError("The receipt does not match the release, weather hours or receptor order")
    return info


def recheck(base, shadow, archive, event):
    day, nxt, both = main.periods(event)
    sites, obs = main.old.receivers(archive,both)
    proof = base/f"proof{event}"
    info = check_receipt(proof/"receipt.json",event,sites,day,both)
    old = timing.pairs(event)
    idx = timing.KEY+["observed"]
    result = None
    for item in info["runs"]:
        arm = item["name"]
        work = base/f"run{event}"/arm
        verified(work,item["sha256"])
        if (item["sha256"]["first/calmet.exe"] != main.met.CALMET_SHA or
                any(item["sha256"][s+"/calpuff.exe"] != main.old.native.ENGINE_HASH for s in ("first","second"))
                or item["sky"] != main.check_sky(work/"first/SURF.DAT",event,arm)
                or any(main.sha(work/s/name) != item[key] for s in ("first","second")
                       for name,key in (("CONT.DAT","restart_sha256"),("CMET.DAT","met_sha256")))):
            raise ValueError("Unverified solver, forcing or restart")
        one,two = [(work/s/"CPUF.LST").read_text("latin1") for s in ("first","second")]
        if item["release_kg"] != main.mid.check_source(one,day) or item["restart_kg"] != 0:
            raise ValueError("Unexpected source mass")
        main.check_restart(two,nxt)
        fields = np.vstack([main.old.concentrations(one,len(sites),day),
                            main.old.concentrations(two,len(sites),nxt)])
        rebuilt = pd.DataFrame(main.concentration_rows(sites,obs,fields,day,nxt))
        exported = pd.read_csv(proof/(arm+".csv"),dtype={"station":str},converters={"measured_pg_m3":float, "model_pg_m3":float})
        pd.testing.assert_frame_equal(rebuilt,exported,check_exact=True)
        frame = rebuilt.rename(columns={"measured_pg_m3":"observed","model_pg_m3":arm})
        frame["longitude"],frame["latitude"] = zip(*(sites[s] for s in frame.station))
        frame["station"] = frame.station.astype(int)
        frame["start_utc"] = pd.to_datetime(frame.start_utc,utc=True)
        frame = frame.sort_values(timing.KEY).reset_index(drop=True)
        if frame.duplicated(timing.KEY).any():
            raise ValueError("Repeated station window")
        first = frame.loc[frame.period=="first",idx].reset_index(drop=True)
        pd.testing.assert_frame_equal(first,old[idx],check_exact=True)
        if result is None:
            result = frame
        else:
            pd.testing.assert_frame_equal(frame[idx+["period"]],result[idx+["period"]],check_exact=True)
            result[arm] = frame[arm]
        control = shadow/f"run{event}"/arm
        item["prior_cloud"] = json.loads((control/"checked.json").read_bytes())
        verified(control,item["prior_cloud"]["sha256"])
        if any(main.sha(control/name) != main.sha(work/"first"/name) for name in ("CMET.INP","CPUF.INP")):
            raise ValueError("Other controls changed between cloud runs")
    result["release"] = event
    return result, info


def summary(frame, events):
    summaries, peaks = [], []
    for event in events:
        selected = frame.loc[frame.release == event]
        for scope in ("legacy","first","crossing","second","full"):
            data = timing.pairs(event) if scope=="legacy" else (
                selected if scope=="full" else selected.loc[selected.period==scope])
            if data.empty:
                continue
            scores = pd.DataFrame([dict(release=event,scope=scope,station=s,**timing.timing(g))
                                   for s,g in data.groupby("station")])
            if scope == "full":
                peaks.append(scores)
            eligible = scores.loc[scores.eligible]
            for arm in timing.ARMS:
                residual = data[arm]-data.observed
                summaries.append(dict(release=event,scope=scope,arm=arm,windows=len(data),
                    stations=len(scores),rmse=np.sqrt((residual**2).mean()),mae=abs(residual).mean(),
                    bias=residual.mean(),eligible=len(eligible),missed=int((eligible[arm+"_peak"]==0).sum()),
                    common=int(eligible.common.sum()),peak_mae=eligible[arm+"_error"].mean(),
                    peak_time_mae_hours=eligible[arm+"_time_error"].mean()))
    return pd.DataFrame(summaries),pd.concat(peaks,ignore_index=True)


def run(base, shadow, archive, dest):
    windows, sources = [], []
    for event in main.RELEASES:
        data,info = recheck(base,shadow,archive,event)
        windows.append(data)
        sources.append(info)
    matrix = pd.concat(windows,ignore_index=True)
    scores, peaks = summary(matrix,main.RELEASES)
    dest.mkdir(parents=True,exist_ok=True)
    for name,frame in (("windows",matrix),("events",scores),("peaks",peaks)):
        frame.to_csv(dest/(name+".csv"),index=False,lineterminator="\n")
    (dest/"native.json").write_bytes((json.dumps(sources,indent=2)+"\n").encode())
    timing.figure(matrix,dest/"errors.png")
    print(matrix.groupby(["release","period"]).size().unstack(fill_value=0))
    print(scores.loc[scores.scope=="full"].pivot(index="release",columns="arm",values="rmse"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base","shadow","archive","dest"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
