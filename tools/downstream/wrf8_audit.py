"""Re-read archived Atlantic WRF +0/+3 h runs. No new native simulation or selection."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from netCDF4 import Dataset, chartostring

if __package__:
    from . import wrf_archive as wa, wrf_baseline as baseline, wrf_update as update, wrf4_fetch
    from .wrf_published_audit import validate_vintage
else:
    import wrf_archive as wa, wrf_baseline as baseline, wrf_update as update, wrf4_fetch
    from wrf_published_audit import validate_vintage

ROOT = Path(__file__).resolve().parents[2]/"docs/validation/downstream"
FOLLOW = ROOT/"followup"
DOC = FOLLOW/"wrf8"
ARMS = ("single","fixed","platform","trial")
PANELS = {"primary": wa.SITES, "transfer": tuple(json.loads((FOLLOW/"sources.json").read_bytes())),
          "coastal": wrf4_fetch.SITES}
VARIABLES = ("T2","U10","V10")
H = timedelta(hours=1)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def roster():
    records = {}
    for base, batch in ((ROOT/"wrf","trial"),(ROOT/"wrf","trial_extra"),
                        (ROOT/"wrf","expand"),(FOLLOW/"wrf3","expand")):
        for day, info in json.loads((base/f"{batch}_runs.json").read_bytes()).items():
            if info["role"] != "new_weather_process":
                continue
            require(day not in records and info["cycle"] == day, "Duplicate or displaced forecast")
            require(not info["adopted"] and info["default"]=="original_GFS"
                    and info["gfs_fraction"]==.75 and info["new_solver_runs"]==5
                    and info["decision_sha256"]=="d8d61e6370b0d928080ec36f9862802d119e83cad5cb13057f023cf351e80790",
                    "Different policy or incomplete native registration")
            records[day] = info
    require(len(records)==30 and len({s for group in PANELS.values() for s in group})==18,
            "Check station panels or forecast count")
    return dict(sorted(records.items()))


def read_fields(raw, dates, keys):
    with Dataset("wrf",memory=raw) as ds:
        require([datetime.fromisoformat(str(d)) for d in chartostring(ds["Times"][:])] == dates,
                "Invalid WRF time support")
        if "T2" in keys:
            require(float(ds.DX)==30000 and datetime.fromisoformat(ds.START_DATE)==dates[0], "WRF geometry")
        result = []
        for i in range(len(dates)):
            fields = {}
            for key in keys:
                units = {"U10":"m s-1","V10":"m s-1","T2":"K","SKINTEMP":"K","SST":"K"}
                if key in units:
                    require(ds[key].units.strip()==units[key], "Incorrect WRF units")
                fields[key] = wa.numeric(ds[key],i)
                require(fields[key].shape==(60,60) and np.isfinite(fields[key]).all(), "Bad WRF frame")
            fields["dx"] = 30000.
            result.append(fields)
        return result


def member(archive, name):
    entry, = [p for p in archive.getmembers() if p.name==name and p.isfile()]
    require(0<entry.size<100*1024**2,"Archive member out of bounds")
    return archive.extractfile(entry).read()


def native(root, day, info, *, base=None):
    start = datetime.strptime(day,"%Y%m%d")
    dates = [start,start+3*H]
    if base is None:
        base, = [root/s for s in ("wrf","wrf-expand","round3-wrf") if (root/s/day).is_dir()]
    runs = {}
    for guest in info["guests"]:
        mode = guest["mode"]
        folder = base/day/mode
        if mode!="single":
            folder = folder/"model"
        runs[mode] = folder/"run.tar"
        require(guest["guest_exit"]==0 and wa.sha(folder/"run.log")==guest["log_sha256"]
                and wa.sha(runs[mode])==guest["run_sha256"],"Changed archive "+day)
    for source, lead in zip(info["GFS"],(0,3),strict=True):
        path = base/day/"forcing"/f"gfs.t00z.pgrb2.0p25.f{lead:03d}.wps.grib2"
        require(source["lead_hours"]==lead and f"/gfs.{day}/00/" in source["url"]
                and wa.sha(path)==source["selected_sha256"],"GFS forcing mismatch")
    initial = "wrfinput_d01"
    history = f"wrfout_d01_{start:%Y-%m-%d}_00:00:00"
    met = [f"met_em.d01.{d:%Y-%m-%d_%H:%M:%S}.nc" for d in dates]
    mask = ("LANDMASK","LAKEMASK","SEAICE","XLAT","XLONG")
    with tarfile.open(runs["single"]) as raw:
        stages = {p.name:member(raw,p.name) for p in raw if p.isfile()
                  and (p.name.endswith((".console",".log")) or p.name=="exits.txt")}
        baseline.check_stages(stages,baseline.STAGES)
        raw_met = [member(raw,k) for k in met]
        skin = []
        for data,when in zip(raw_met,dates,strict=True):
            with Dataset("wps",memory=data) as ds:
                require("SST" not in ds.variables,"Unexpected raw WPS SST")
            skin.append(read_fields(data,[when],("SKINTEMP",))[0]["SKINTEMP"])
        first = read_fields(member(raw,initial),[start],(*mask,"SST"))[0]
        config = update.update_config(member(raw,"namelist.input"))
    date = start-timedelta(days=16)
    source = base/"sst"/f"oisst-avhrr-v02r01.{date:%Y%m%d}.nc"
    pin = info["origin"]
    validate_vintage(day, pin, info["dates"], source)
    aux,ice = wa.lookup_day(source,date,first)
    x = first["SST"]
    ocean = ((first["LANDMASK"]==0)&(first["LAKEMASK"]==0)&(first["SEAICE"]==0)
             &np.isfinite(aux)&~(ice>0))
    y = np.where(ocean,aux,x).astype("f4").astype(float)
    support = ocean & (x!=y)
    require(support.sum()==info["support"],"Changed common mask")
    outputs, receipts = {}, []
    for arm,share in zip(ARMS,(1.,.5,1.,.75),strict=True):
        target = (x*share+y*(1-share)).astype("f4")
        with tarfile.open(runs["trial" if arm=="trial" else "review"]) as archive:
            def get(key):
                return member(archive,arm+"/"+key)
            require(get("exits.txt").splitlines()[-2:]==[b"real.exe 0",b"wrf.exe 0"]
                    and baseline.settings(get("namelist.output"))=={"SST_UPDATE":1,"SST_SKIN":0}
                    and get("namelist.input")==config,"Incorrect effective settings")
            for i, filename in enumerate(met):
                staged = get(filename)
                require(not update.compare_fields(raw_met[i],staged,("SST",)),"Non-SST forcing drift")
                expected = skin[i].copy()
                expected[support] = target[support]
                np.testing.assert_array_equal(read_fields(staged,[dates[i]],("SST",))[0]["SST"],expected)
            boundary, flow = get("wrfbdy_d01"), get("wrflowinp_d01")
            if arm=="single":
                original_boundary, original_flow = boundary,flow
            else:
                require(not update.compare_fields(original_boundary,boundary)
                        and not update.compare_fields(original_flow,flow,("SST",)), "Non-SST drift")
            real, = read_fields(get(initial),[start],(*mask,"SST"))
            frames = read_fields(get(history),dates,(*mask,"SST",*VARIABLES))
            aux_frames = read_fields(flow,dates,("SST",))
            for frame in [real,*frames,*aux_frames]:
                np.testing.assert_array_equal(frame["SST"][support],target[support])
            for frame in [real,*frames]:
                for key in mask:
                    np.testing.assert_array_equal(frame[key],first[key])
            outputs[arm] = frames
            counts = {}
            for lead, frame, ref in zip((0,3),frames,outputs["single"],strict=True):
                np.testing.assert_array_equal(frame["SST"][~support],ref["SST"][~support])
                for key in ("SST",*VARIABLES):
                    counts[f"{key}_{lead}h"] = int(np.sum(frame[key]!=ref[key]))
            if arm=="platform":
                require(not any(counts.values()),"Unexpected default response")
            receipts.append(dict(cycle=day,arm=arm,ocean_cells=int(ocean.sum()),support=int(support.sum()),
                                 lag_days=16,raw_sst=False,transfer_max_K=0,**counts))
    return outputs,receipts


def extract(root,temp, *, cases=None, base=None):
    temp.mkdir(exist_ok=True,parents=True)
    receipts = []
    for day,info in (roster() if cases is None else cases).items():
        frames,checks = native(root,day,info,base=base)
        np.savez_compressed(temp/f"{day}.npz",**{
            f"{a}_{i}_{k}":v for a,vals in frames.items() for i,frame in enumerate(vals)
            for k,v in frame.items()})
        receipts.extend(checks)
        print(day,len(receipts),flush=True)
    pd.DataFrame(receipts).to_csv(temp/"verified.csv",index=False,lineterminator="\n")


def weather(root,primary23,temp, *, cases=None):
    """Restrict each annual input to pinned annual files, passed QC, nearest ±10 min."""
    sources = json.loads((FOLLOW/"sources.json").read_bytes())
    coastal = json.loads((FOLLOW/"wrf4/weather.json").read_bytes())
    latest = {x["key"]:x["source"]["sha256"] for x in json.loads((FOLLOW/"wrf3/weather.json").read_bytes())}
    cases = roster() if cases is None else cases
    selected = []
    for panel,stations in PANELS.items():
        for year in sorted({int(day[:4]) for day in cases}):
            for sid in stations:
                name = f"GHCNh_{sid}_{year}.psv"
                if panel=="coastal":
                    base,digest = root/"round4-wrf",coastal[name]["sha256"]
                elif year==2024:
                    base,digest = root/"round3-wrf",latest[sid]
                elif panel=="transfer":
                    base,digest = root/"round2/stations",sources[sid]
                else:
                    base = primary23
                    digest, = {info["GHCNh_sha256"][sid] for d,info in cases.items() if d.startswith("2023")}
                require(wa.sha(base/name)==digest,"Changed annual archive "+name)
                entries = wa.observations(base/name,sid,datetime(year,1,1),datetime(year,12,31,23))["passed"]
                for day in cases:
                    if not day.startswith(str(year)):
                        continue
                    for lead in (0,3):
                        point = wa.nearest_observation(entries,datetime.strptime(day,"%Y%m%d")+lead*H)
                        if point:
                            selected.append((panel,day,lead,sid,point[0].isoformat(),*point[1:]))
            print(year,panel,len(selected),flush=True)
    (temp/"observations.json").write_text(json.dumps(selected), encoding="utf-8")


def historic_pairs():
    cases = roster()
    buoy,station = [],[]
    def select(path):
        rows = pd.read_csv(path,dtype={"cycle":str})
        return rows[rows.cycle.isin(cases)]

    for base,batch in ((ROOT/"wrf","trial"),(ROOT/"wrf","trial_extra"),
                       (ROOT/"wrf","expand"),(FOLLOW/"wrf3","expand")):
        buoy.append(select(base/f"{batch}_sst_pairs.csv"))
        station.append(select(base/f"{batch}_pairs.csv").query("qc=='passed'"))
    station.extend([select(FOLLOW/"new_pairs.csv"),select(FOLLOW/"wrf3/extra_pairs.csv").query("qc=='passed'"),
                    select(FOLLOW/"wrf4/pairs.csv")])
    buoys = pd.concat(buoy,ignore_index=True)
    stations = pd.concat(station,ignore_index=True)
    require(not buoys.duplicated(["cycle","station"]).any() and len(buoys)==689,
            "Changed SST pairs")
    require(not stations.duplicated(["cycle","station","arm"]).any() and len(stations)==531*4,
            "Changed +3 h station pairs")
    return stations,buoys


def evaluate(temp, cases, buoys):
    weather_data = json.loads((temp/"observations.json").read_bytes())
    lookup = {(day,h,sid):(datetime.fromisoformat(t),*rest) for _,day,h,sid,t,*rest in weather_data}
    require(len(lookup) == len(weather_data), "Duplicate station records")
    rows,measures = [],[]
    previous = None
    for day,info in cases.items():
        with np.load(temp/f"{day}.npz",allow_pickle=False) as cache:
            values = {k:cache[k] for k in cache}
        start = datetime.strptime(day,"%Y%m%d")
        gap = (start-previous).days if previous else None
        require(gap is None or gap>0,"Overlapping +3h windows")
        previous = start
        field = buoys.loc[buoys.cycle==day]
        require(len(field)==info["buoy_count"], "Mismatched buoy cohort")
        for arm in ARMS:
            retrieved = values[f"{arm}_0_SST"][field.row,field.col]
            np.testing.assert_allclose(retrieved,field[arm+"_K"],rtol=0,atol=1e-10)
            rmse = round(float(np.sqrt(np.mean(np.square(retrieved-field.observed_K)))),5)
            measures.append(dict(cycle=day,lead=0,panel="buoy",arm=arm,paired=len(field),rmse_K=rmse,
                                 gap_days=gap))
        for i,lead in enumerate((0,3)):
            stamp = start+lead*H
            frames = {a:{key:values[f"{a}_{i}_{key}"] for key in ("XLAT","XLONG","LANDMASK","dx",*VARIABLES)}
                      for a in ARMS}
            for panel,sids in PANELS.items():
                matched = {a:[] for a in ARMS}
                for sid in sids:
                    obs = lookup.get((day,lead,sid))
                    if not obs:
                        continue
                    pairs = {a:wa.pair(frame,stamp,obs) for a,frame in frames.items()}
                    if not all(pairs.values()):
                        continue
                    require(len({(r["row"],r["col"]) for r in pairs.values()})==1,"Changed receptor")
                    for a,pair in pairs.items():
                        row = dict(cycle=day,panel=panel,lead=lead,station=sid,arm=a,**pair)
                        matched[a].append(row)
                        rows.append(row)
                for a,pairs in matched.items():
                    summary = wa.summarize(day,"passed",pairs,len(sids))
                    require(summary["paired"]>0,"No comparable stations")
                    measures.append(dict(cycle=day,lead=lead,panel=panel,arm=a,paired=summary["paired"],
                                         rmse_C=summary["rmse_C"],rmse_m_s=summary["rmse_m_s"],gap_days=gap))
    return pd.DataFrame(rows), pd.DataFrame(measures)


def score(temp,out):
    stations,buoys = historic_pairs()
    actual, metrics = evaluate(temp, roster(), buoys)
    idx = ["cycle","station","arm"]
    check = actual.query("lead==3").set_index(idx).sort_index()
    original = stations.set_index(idx).sort_index()
    pd.testing.assert_index_equal(check.index,original.index)
    for key in ("obs_utc","wrf_utc"):
        np.testing.assert_array_equal(check[key],original[key])
    for key in ("wrf_C","wrf_m_s","obs_C","obs_m_s","row","col","distance_km"):
        np.testing.assert_allclose(check[key],original[key],rtol=0,atol=1e-10)
    totals = compare(metrics)
    out.mkdir(parents=True,exist_ok=True)
    (out/"verified.csv").write_bytes((temp/"verified.csv").read_bytes())
    metrics.to_csv(out/"cycles.csv",index=False,lineterminator="\n",float_format="%.5f")
    totals.to_csv(out/"comparisons.csv",index=False,lineterminator="\n",float_format="%.7f")
    actual.query("lead==0").to_csv(out/"initial.csv",index=False,lineterminator="\n",float_format="%.9f")
    figure(metrics,actual,buoys,out)


def compare(metrics, *, days=None):
    days = set(roster() if days is None else days)
    expected = {(day, lead, panel, arm) for day in days for lead in (0, 3)
                for panel in (*PANELS, "buoy") if lead == 0 or panel != "buoy" for arm in ARMS}
    keys = ["cycle", "lead", "panel", "arm"]
    require(bool(days) and len(metrics) == len(expected)
            and set(metrics[keys].itertuples(index=False, name=None)) == expected
            and metrics.paired.gt(0).all()
            and metrics.groupby(keys[:-1]).paired.nunique().eq(1).all(),
            "Incomplete weather cohort or unequal observation counts")
    result = []
    for (lead,panel),data in metrics.groupby(["lead","panel"]):
        for unit in (("K",) if panel=="buoy" else ("C","m_s")):
            x = data.pivot(index="cycle",columns="arm",values="rmse_"+unit)
            require(np.isfinite(x.to_numpy()).all() and x.ge(0).all().all(), "Incomplete weather cohort")
            for arm,ref in (("platform","single"),("platform","fixed"),("trial","single"),
                            ("trial","fixed"),("fixed","single")):
                delta = (x[arm]-x[ref]).round(5)
                result.append(dict(lead=lead,panel=panel,unit=unit,arm=arm,reference=ref,
                                   pairs=data.loc[data.arm==arm,"paired"].sum(),
                                   mean_cycle_RMSE=x[arm].mean(),reference_mean=x[ref].mean(),
                                   delta=delta.mean(),improved=int((delta<0).sum()),tied=int((delta==0).sum()),
                                   worse=int((delta>0).sum())))
    return pd.DataFrame(result)


def figure(metrics,actual,buoys,out):
    """Illustrate contrasting events using a single declared diagnostic, without re-selection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    primary = metrics.query("lead==3 and panel=='primary'").pivot(index="cycle",columns="arm",values="rmse_C")
    delta = primary.trial-primary.single
    events = (delta.idxmin(),delta.idxmax())
    fig,axes = plt.subplots(2,3,figsize=(12,7))
    fig.subplots_adjust(top=.78,bottom=.14,left=.075,right=.98,hspace=.50,wspace=.30)
    fig.text(.075,.93,"Atlantic coast   /   A better and a worse temperature forecast",
             fontsize=18,weight="bold",color="#15304c")
    fig.text(.075,.87,"Trial vs original GFS   •   Change in absolute error at each site   •   SST at initialization, weather at +3 h",
             fontsize=11,color="#435977")
    cols = [("K","Buoy SST   /   K"),("C","Air temperature   /   °C"),("m_s","Wind speed   /   m/s")]
    for j,(unit,label) in enumerate(cols):
        series = []
        for day in events:
            if j==0:
                s = buoys[buoys.cycle==day].sort_values("lat_deg")
                series.append((s.trial_K-s.observed_K).abs()-(s.single_K-s.observed_K).abs())
            else:
                s = actual.query("cycle==@day and lead==3 and panel=='primary'").copy()
                s["ae"] = (s["obs_"+unit]-s["wrf_"+unit]).abs()
                v = s.pivot(index=["lat","station"],columns="arm",values="ae").sort_index()
                series.append(v.trial-v.single)
        limit = max(s.abs().max() for s in series)*1.15
        for i,(day,s) in enumerate(zip(events,series)):
            ax = axes[i,j]
            ax.set_ylim(-limit,limit)
            ax.axhline(0,color="#64778b",lw=.8)
            ax.grid(axis="y",color="#d7e2eb",lw=.6)
            ax.set_axisbelow(True)
            ax.bar(range(len(s)),s,color=np.where(s>0,"#cc593c","#007566"),width=.7)
            ax.spines[:].set_visible(False)
            ax.set_xticks([])
            ax.tick_params(axis="y",colors="#52677e",length=0,labelsize=9)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            subset = metrics[(metrics.cycle==day)&(metrics.panel==("buoy" if not j else "primary"))
                             &(metrics.lead==(3 if j else 0))].set_index("arm")["rmse_"+unit]
            ax.set_title(f"{day[:4]}-{day[4:6]}-{day[6:]}    {label}\n"
                         f"RMSE change  {subset.trial-subset.single:+.5f}",
                         loc="left",color="#163655",fontsize=10.5,pad=9)
    fig.text(.075,.055,"Lower error",color="#007566",weight="bold",fontsize=10)
    fig.text(.195,.055,"Higher error",color="#cc593c",weight="bold",fontsize=10)
    fig.text(.33,.055,"Sites ordered south to north in each panel. Weather uses the six original stations.",
             color="#435977",fontsize=10)
    fig.savefig(out/"examples.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","primary23","temp","out"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    extract(args.root,args.temp)
    weather(args.root,args.primary23,args.temp)
    score(args.temp,args.out)
