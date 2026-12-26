"""Joint source-to-outlet audit of the locked 2019 replay. Never relaunch or retune."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/swat"
REF = BASE / "calendar" / "2019"
ARMS = ("single", "fixed", "uniform", "candidate", "delivered")
DATES = pd.date_range("2019-01-01", "2019-12-31")


def frame(name):
    return pd.read_csv(REF/name, dtype={k: str for k in ("huc", "site", "zone", "huc8", "station_id", "station_huc12", "project_huc12")})


def write(path, data):
    data.to_csv(path, index=False, lineterminator="\n")


def replay(data, work, out):
    from swat_native import digest
    from swat_results import (audit_weather, discharge_path, gauge_observations,
                              metrics, upstream)
    cases = frame("../../expanded/cases.csv").set_index("huc8", verify_integrity=True)
    scores = frame("scores.csv").set_index(["huc","arm"], verify_integrity=True)
    receipts = frame("receipts.csv").set_index(["huc","arm"], verify_integrity=True)
    coords = frame("diagnostics.csv").set_index("huc", verify_integrity=True)
    review = frame("zone_audit.csv").set_index(["huc","zone"], verify_integrity=True)
    if (len(cases) != 30 or not cases.station_id.is_unique or not cases.external_recalls.eq(0).all()
            or len(receipts) != 150 or len(scores) != 150):
        raise ValueError("Invalid locked cohort")
    output, rosters, daily = [], [], []
    for h, case in cases.iterrows():
        where = work/"swat"/h
        policy = where/"policy/decisions.json"
        plan = json.loads(policy.read_bytes())
        source = work / "usgs" / (case.station_id + ".2019.csv")
        observed = gauge_observations(source, case.station_id, DATES)
        ok = observed.eligible.eq(1)
        pairs = pd.read_csv(where/"pairs.csv", parse_dates=["date"]).set_index("date")
        if (not pairs.index.equals(DATES) or not pairs.eligible.equals(observed.eligible)
                or ok.sum() != case.eligible_days or not np.allclose(
                    pairs.observed[ok], observed.flow_m3s[ok], atol=1e-9, rtol=0)):
            raise ValueError("Changed gauge days " + h)
        calibration = set()
        for arm in ARMS:
            info = receipts.loc[(h,arm)]
            record = scores.loc[(h,arm)]
            base = (data if info.previous_verified_control else work)/"swat"/h
            native = base / info.run
            log = base / (info.run + ".log")
            receipt = json.loads((base / (info.run + ".json")).read_bytes())
            if (info.site != case.station_id or info.exit or receipt["exit"] or not receipt["success"] or
                    info.channel != case.channel or info.comid != case.comid or
                    digest(source) != info.observations_sha256 or digest(policy) != info.policy_sha256 or
                    digest(log) != info.log_sha256 or not (native / "success.fin").is_file() or
                    digest(discharge_path(native, case.comid, case.channel)) != info.flow_sha256):
                raise ValueError("Invalid receipt " + h + " " + arm)
            for key in ("chandeg.con", "outlet.con", "reservoir.con", "calibration.cal", "recall.rec"):
                if digest(native/key) != receipt["inputs"][key]:
                    raise ValueError("Input digest changed " + key)
            calibration.add(receipt["inputs"]["calibration.cal"])
            path = discharge_path(native, case.comid, case.channel)
            with path.open(encoding="ascii") as src:
                title = next(src).split()
                actual = np.asarray([float(r[6])/86400. for line in src
                                     if (r := line.split()) and r[3] == "2019"])
            if (title[6] != "flo" or len(actual) != 365 or
                    not np.allclose(actual, pairs[arm], rtol=0., atol=1e-9)):
                raise ValueError("Changed discharge " + h)
            values = metrics(pairs.observed[ok], pairs[arm][ok])
            for field, value in values.items():
                if not (value == record[field] if isinstance(value,str) else
                        np.isclose(value,record[field],atol=1e-8,rtol=0)):
                    raise ValueError("Mismatch " + h + " " + arm + " " + field)
            if arm == "delivered":
                if digest(native/"lsunit_wb_day.txt") != info.LSU_sha256:
                    raise ValueError("LSU readback mismatch " + h)
                linked = upstream(native, case.channel)
                check = audit_weather(where, native, arm, plan, linked)
                if any(check[k] != record[k] for k in check):
                    raise ValueError("Changed rainfall " + h)
                cal = (native/"calibration.cal").read_text(encoding="latin1").splitlines()
                local = (native/"recall.rec").read_text(encoding="latin1").splitlines()[2:]
                if any(row.split()[1].startswith("in_") for row in local if row.strip()):
                    raise ValueError("External inflow")
                for z, params in plan.items():
                    prior = review.loc[(h,z)]
                    if int(z in linked) != prior.connected:
                        raise ValueError("Changed upstream zone")
                    if z in linked:
                        ref = params["reference"] or ""
                        donors = sorted(params["donors_km"] or {})
                        if ref and ref in donors:
                            raise ValueError("Local rain proxy appears as donor")
                        rosters.append(dict(huc=h, zone=z, reference=ref, donors="|".join(donors),
                                            changed=prior.changed_days, direct=prior.aux_amount_days))
        if len(calibration)!=1:
            raise ValueError("Calibration changed")
        output.append(dict(huc=h,site=case.station_id,latitude=coords.loc[h].latitude,
                           longitude=coords.loc[h].longitude,station_huc12=case.station_huc12,
                           project_huc12=case.project_huc12,channel=case.channel,comid=case.comid,
                           n=int(ok.sum()),local_sources=sum(bool(row.strip()) for row in local),
                           calibration_sha256=calibration.pop(),parameter_rows=int(cal[1].strip()),
                           upstream_zones=len(linked),**check))
        daily.append(pairs.reset_index().assign(huc=h,site=case.station_id))
        print(h, check, flush=True)
    out.mkdir(exist_ok=False,parents=True)
    for file, items in (("inputs", pd.DataFrame(output)), ("rain_network",pd.DataFrame(rosters)),
                        ("daily", pd.concat(daily,ignore_index=True))):
        write(out/(file+".csv"),items)


def split_days(rows, control):
    """Leave one date out without refitting. Differences do not change published outcomes."""
    if rows.date.duplicated().any() or len(rows) < 3:
        raise ValueError("Incomplete or duplicated sample")
    sq = (rows[["delivered",control]].to_numpy() - rows.observed.to_numpy()[:,None])**2
    if not np.isfinite(sq).all():
        raise ValueError("Missing observation")
    score = np.sqrt(sq.mean(axis=0))
    full = score[0] - score[1]
    leave = np.sqrt(np.maximum(0., sq.sum(axis=0)-sq)/(len(rows)-1))
    change = leave[:,0]-leave[:,1]
    opposite = ((full < -1e-9) & (change > 1e-9)) | ((full > 1e-9) & (change < -1e-9))
    return dict(lo_rmse=change.min(), hi_rmse=change.max(), reversals=int(opposite.sum()),
                omitted_dates="|".join(rows.date[opposite]))


def shared(network):
    sets = {}
    for h, subset in network.groupby("huc"):
        refs = set(subset.reference.dropna()) - {""}
        donors = {d for text in subset.donors.dropna() for d in text.split("|") if d}
        sets[h] = refs, donors
    edges = []
    for a,b in combinations(sorted(sets),2):
        r,s = sets[a]
        p,q = sets[b]
        common = (r|s) & (p|q)
        if common:
            edges.append(dict(left_huc=a, right_huc=b, common=len(common), both_reference=len(r&p),
                              both_donor=len(s&q), different_role=len((r&q)|(s&p)),
                              stations="|".join(sorted(common))))
    return pd.DataFrame(edges)


def analyze(folder):
    def load(key):
        return pd.read_csv(folder/(key+".csv"),dtype={"huc":str,"site":str,"zone":str})
    inputs, network, pairs = map(load, ["inputs","rain_network","daily"])
    score = frame("scores.csv").set_index(["huc","arm"])
    control = frame("comparisons.csv").set_index(["huc","control"])
    edges = shared(network)
    write(folder/"shared.csv",edges)
    stats = []
    for h, days in pairs[pairs.eligible.eq(1)].groupby("huc"):
        delivery = score.loc[(h, "delivered")]
        local = network[network.huc.eq(h)]
        prior = inputs[inputs.huc.eq(h)].iloc[0]
        if (len(days) != prior.n or local.changed.sum() != prior.upstream_changes
                or len(local) != prior.upstream_zones):
            raise ValueError("Coverage mismatch")
        row = dict(huc=h, site=delivery.site, eligible=len(days), direct_days=int(local.direct.sum()),
                   edited_upstream_zones=int(local.changed.gt(0).sum()),
                   peer_basins=int((edges.left_huc.eq(h) | edges.right_huc.eq(h)).sum()))
        for ref in ("single","fixed"):
            effect = control.loc[(h,ref)]
            before = score.loc[(h,ref)]
            if not np.isclose(delivery.rmse-before.rmse,effect.delta_rmse,rtol=0,atol=1e-9):
                raise ValueError("Published score changed")
            impact = effect[["result","delta_rmse","delta_nse","delta_kge","delta_abs_pbias_pp",
                             "delta_abs_peak","delta_abs_lag"]].to_dict()
            row.update({ref+"_"+k:v for k,v in {**impact, **split_days(days,ref)}.items()})
        stats.append(row)
    result = pd.DataFrame(stats)
    write(folder/"joint.csv",result)
    print(pd.crosstab(result.single_result,result.fixed_result))
    print("Upstream station overlap",len(edges),sum(result.peer_basins.gt(0)))
    print("Upstream modified",sum(inputs.upstream_changes.gt(0)),
          "local rainfall",int(result.direct_days.sum()))
    for ref in ("single","fixed"):
        rows = result[result[ref+"_reversals"].gt(0)]
        print(ref, "one-day reversals", rows[["huc",ref+"_omitted_dates"]].to_dict("records"))
    print(result[result.single_result.eq("better") & result.fixed_result.eq("better")][["huc","single_delta_kge","single_delta_abs_peak","fixed_delta_abs_peak"]])


def draw(folder):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager

    fonts = {f.name for f in fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian"]
    font = next((k for k in preferred if k in fonts), None)
    if not font:
        raise ValueError("Install a Chinese font (e.g. Noto Sans CJK SC)")
    ink, blue, rust, grid = "#12334D", "#027774", "#B64627", "#DDE4E7"
    mpl.rcParams.update({"font.family":["DejaVu Sans",font], "font.size":10,
                         "text.color":ink, "axes.labelcolor":ink, "xtick.color":ink,
                         "ytick.color":ink,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False})
    data = pd.read_csv(folder/"joint.csv",dtype={"huc":str,"site":str})
    daily = pd.read_csv(folder/"daily.csv",dtype={"huc":str},parse_dates=["date"])
    data = data.sort_values(["single_delta_rmse","huc"]).reset_index(drop=True)
    fig = plt.figure(figsize=(15.2,10),facecolor="white")
    fig.text(.04,.948,"SWAT+   /   2019 年降水交付与河段日流量", fontsize=21, weight="bold")
    fig.text(.04,.907,"30 个流域各计一次    ·    9,211 个合格站日    ·    负值表示交付误差更小    ·    两列横轴刻度不同", fontsize=11)
    fig.text(.04,.842,"A    日流量 RMSE 之差（m³/s）",fontsize=13,weight="bold")
    fig.text(.04,.807,"按交付减单源排序。圆点与横线为全年结果，短竖线为持平。",fontsize=9)
    for pos,(ref,label) in enumerate([("single","减原始单源"),("fixed","减固定各半")]):
        ax = fig.add_axes([.124+pos*.166,.129,.142,.618])
        ax.set_title(label,fontsize=10,pad=10,color=ink)
        ax.axvline(0,color="#95A9B3",lw=.8)
        for i, r in data.iterrows():
            effect = r[ref+"_delta_rmse"]
            color = blue if effect < 0 else rust if effect > 0 else "#91A7B3"
            if i%2 == 0:
                ax.axhspan(i-.46,i+.46,color="#F5F8F9",zorder=-1)
            ax.hlines(i,min(0,effect),max(0,effect),color=color,lw=2)
            ax.plot(effect,i,"o" if effect else "|",color=color,ms=4)
        ax.set_yticks(np.arange(len(data)),data.huc if not pos else [""]*len(data))
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_ylim(len(data)-.45,-.55)
        ax.set_xlim((-.075,.018) if not pos else (-3.6,3.6))
        ax.set_xticks([-.06,-.04,-.02,0] if not pos else [-3,-1.5,0,1.5,3])
    for j, row in enumerate((data.iloc[0],data.iloc[-1])):
        top = .842-j*.388
        part = daily[daily.huc.eq(row.huc)]
        desc = ("B    改善幅度最大" if not j else "C    退化幅度最大")
        fig.text(.493,top,f"{desc}    /    {row.huc}    ·    USGS {row.site}",fontsize=13,weight="bold")
        fig.text(.493,top-.032,f"交付减单源    RMSE {row.single_delta_rmse:+.5f} m³/s    ·    峰值绝对误差 {row.single_delta_abs_peak:+.4f} m³/s",fontsize=10)
        ax = fig.add_axes([.544,top-.218,.422,.162])
        sub = fig.add_axes([.544,top-.292,.422,.055])
        for name,clr,ls,label in (("fixed","#b27c26","-","固定各半"),("uniform","#75659C","--","统一"),
                                  ("candidate","#679ED3","-.","复核前"),("single",ink,"-","单源"),
                                  ("delivered",blue,"--","交付")):
            ax.plot(part.date,part[name],label=label,color=clr,ls=ls,lw=1.15)
        ax.scatter(part.date,part.observed,s=4,c=rust,label="实测",zorder=5)
        sub.axhline(0,color="#94A8B4",lw=.8)
        sub.plot(part.date,part.delivered-part.single,lw=1,color=blue)
        ax.set_ylabel("流量  m³/s")
        sub.set_ylabel("差  m³/s",fontsize=9)
        for pane in (ax,sub):
            pane.set_xlim(DATES[0],DATES[-1])
            pane.set_xticks(DATES[DATES.day==1], [str(k)+"月" for k in range(1,13)])
            pane.grid(axis="y",lw=.5,color=grid)
            pane.tick_params(labelsize=8,length=0,pad=4,labelbottom=pane is sub)
    ax.legend(ncol=6,loc="lower left",bbox_to_anchor=(-.12,-.87),handlelength=2.0,
              columnspacing=1.15,frameon=False,fontsize=9)
    fig.text(.04,.047,"B、C 按相对单源的年度差值选取。小图为逐日交付流量减单源流量。实测空白处未参与评分。",fontsize=10)
    fig.savefig(folder/"flow.png",dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "replay", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    replay(args.archive, args.replay, args.output)
    analyze(args.output)
    draw(args.output)
