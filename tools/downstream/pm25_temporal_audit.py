"""Paired audit of pm25_replay8 and pm25_midyear8. Standard library only.

Old and new daily inputs, roster, scoring and locked controls must agree.
An absent window is reported as pending (use --strict for final publication).
Missing frozen control scores are counted as unverified, never as matches.
Optionally supply additional columns in sites.csv or a controls.csv keyed by
aqs with review_global, review_fixed, key and control. No test-driven tuning.
"""
import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

PANELS = ("pm25main", "pm25reserve", "pm25mid", "back1", "earlier", "back3", "older", "back5", "back6")
EXPECTED = dict(zip(PANELS, (104,22,78,48,37,28,23,17,10)))
FACTS = ("panel","year","site","aqs","day","observed","background","idw","disagreement",
         "train_p90","high","large_gap","background_rmse","allowance")
LOCK = ("year","site","panel","aqs","included","detail","days","last_fit","confirm","first_test","last_test")
BASE = "original_background"
DYNAMIC = "DYNAMIC_VALIDATED"
EPS = 1e-6


def check(condition, *context):
    if not condition:
        raise ValueError(" ".join(map(str,context)))


def flag(value):
    check(value in ("True","False"), "Bad flag", value)
    return value == "True"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, *fields):
    result = {}
    for r in rows:
        key = tuple(r.get(k,"") for k in fields)
        check(key not in result,"Duplicate key",key)
        result[key] = r
    return result


def score_equal(x,y):
    return math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-12)


def load(folder):
    sites = read(folder / "sites.csv")
    check(sites, "Empty sites file",folder)
    roster = {}
    if "included" not in sites[0]:
        roster = index(read(folder / "roster.csv"),"year","site","role")
        for row in sites:
            row["aqs"] = roster[row["year"],row["site"],"target"]["aqs"]
        check(len(roster)==3*len(sites),"Incomplete donor list",folder)
    else:
        check(len(sites)==126, "Incomplete station roster", folder)
    metadata = {s["aqs"]:tuple(s.get(k,"") for k in LOCK) for s in sites}
    check(len(metadata)==len(sites) and all(k.isdigit() and len(k)==9 for k in metadata),
          "Invalid or repeated AQS station", folder)
    selected = {s["aqs"]:s for s in sites if flag(s.get("included","True"))}
    for source in ("controls","stages"):
        path = folder / (source+".csv")
        if path.exists():
            entries = index(read(path),"aqs")
            for sid, s in selected.items():
                for k in ("review_global","review_fixed","key","control","confirmation","confirmed_methods"):
                    v = entries.get((sid,),{}).get(k,"")
                    if v:
                        check(not s.get(k) or s[k]==v, path,sid,"Conflicting",k)
                        s[k] = v
    daily = defaultdict(list)
    for row in read(folder / "daily.csv"):
        daily[row["aqs"]].append(row)
    check(set(daily)==set(selected),"Daily cohort differs from roster",folder)
    return metadata, roster, selected, daily


def methods(stage, rows):
    # Count only distinct transformations which actually changed future values.
    # Opaque station_repair IDs have no algorithm meaning without a recipe.
    changed = {r["route"] for r in rows if abs(float(r["candidate"])-float(r["background"])) > EPS}
    if len(changed) < 2:
        return False, False
    active = set(stage.get("confirmation","").split("|")) - {BASE,""}
    confirmed = set(stage.get("confirmed_methods","").split("|")) - {""}
    if active == changed and confirmed:
        return len(confirmed)>1, False
    known, ambiguous = set(), False
    for r in rows:
        if r["route"] not in changed:
            continue
        if r.get("method"):
            known.add(r["method"])
            continue
        name = r["route"].split("/")[-1]
        name = {"supported_ratio":"bias.prior_series_ratio","supported_idw":"idw"}.get(name,name)
        if name in ("idw","bias.prior_series_ratio","source_affine","station.bias.holdout"):
            known.add(name)
        else:
            ambiguous = True
    return len(known)>1, ambiguous and len(known)<2


def measure(sid, stage, rows):
    product = flag(stage["product"])
    dynamic = stage["verdict"] == DYNAMIC
    check(not product or stage["verdict"] in (DYNAMIC,"UNIFORM_VALIDATED"),sid,"Invalid release")
    check(not (product and flag(stage["trial"])), sid, "Trial classified as released")
    changed, routes = set(), set()
    sums = Counter()
    check(len(rows)==60 and len(index(rows,"day"))==60, sid, "Missing or duplicate dates")
    check(len({r["train_p90"] for r in rows})==1, sid, "Changed high threshold")
    scale = math.sqrt(math.fsum((float(r["background"])-float(r["observed"]))**2 for r in rows)/60)
    if stage.get("first_test"):
        check(stage["last_fit"] < stage["confirm"] < stage["first_test"] == rows[0]["day"]
              and stage["last_test"] == rows[-1]["day"], sid, "Window dates")
    for r in rows:
        for field in ("panel","year","site","aqs"):
            check(stage.get(field)==r.get(field), sid,field,"wrong daily label")
        obs,bg,cand,out,idw = [float(r[k]) for k in ("observed","background","candidate","delivered","idw")]
        check(all(math.isfinite(x) and x>=0 for x in (obs,bg,cand,out,idw)),sid,"Nonphysical value")
        check(flag(r["product"])==product and out==(cand if product else bg),sid,"Delivery mismatch",r["day"])
        check(r["route"] and (r["route"]!=BASE or cand==bg),sid,"Background route changed")
        high = flag(r["high"])
        ref = abs(bg-obs)
        threshold = float(r["allowance"])
        check(score_equal(r["background_rmse"],scale) and score_equal(threshold,.20*max(ref,scale))
              and high==(obs>=float(r["train_p90"])),sid,"Risk convention changed")
        excess = abs(cand-obs)-ref
        check(score_equal(excess,r["excess"]) and flag(r["severe"])==(excess>threshold),sid,"Severity mismatch")
        routes.add(r["route"])
        if abs(cand-bg)>EPS:
            changed.add(r["route"])
        sums["high_days"] += int(high)
        for name,value in (("background",bg),("idw",idw),("candidate",cand),("delivery",out)):
            sums[name+"_sse"] += (value-obs)**2
            sums[name+"_sae"] += abs(value-obs)
            if name not in ("candidate","delivery"):
                continue
            diff = abs(value-obs)-ref
            sums[name+"_changed_days"] += int(abs(value-bg)>EPS)
            sums[name+"_improved"] += int(diff < -EPS)
            sums[name+"_high_worse"] += int(high and diff>EPS)
            sums[name+"_high_severe"] += int(high and diff>threshold)
            sums[name+"_ordinary_severe"] += int(not high and diff>threshold)
            sums[name+"_ordinary_worse"] += int(not high and diff>EPS)
    for k,f in (("background","base_rmse"),("idw","idw_rmse"),("candidate","candidate_rmse"),("delivery","default_rule_rmse")):
        if stage.get(f):
            check(score_equal(math.sqrt(sums[k+"_sse"]/60),stage[f]),sid,f)
    multi,unknown = methods(stage,rows)
    sums.update(days=60,windows=1,products=int(product),dynamic_products=int(product and dynamic),
                trial_only=int(flag(stage["trial"])),dynamic_verdicts=int(dynamic),
                candidate_switches=int(len(routes)>1), candidate_multiple=int(multi),
                candidate_unknown=int(unknown),delivery_multiple=int(product and dynamic and multi),
                delivery_unknown=int(product and dynamic and unknown),
                dynamic_changed=int(product and dynamic and bool(changed)),
                background_switch=int(product and dynamic and BASE in routes and bool(changed) and not multi and not unknown))
    return sums


def day_changes(before, after):
    """Explain transitions in actual delivery error on already matched dates."""
    counts = Counter(common=0, added=0, removed=0, opposite=0, exact_background=0, overshot=0)
    for old, new in zip(before, after, strict=True):
        target, base = float(old["observed"]), float(old["background"])
        loss = abs(target - base)
        prior = abs(float(old["delivered"]) - target) - loss > EPS
        now = abs(float(new["delivered"]) - target) - loss > EPS
        if prior:
            counts["common" if now else "removed"] += 1
        elif now:
            counts["added"] += 1
            if base == target:
                counts["exact_background"] += 1
            elif (float(new["delivered"]) - base) * (target - base) < 0:
                counts["opposite"] += 1
            else:
                counts["overshot"] += 1
    return counts


def compare(panel, before, after, seen, reference=None, *, changes=None):
    lm,lr,ls,ld = load(before)
    # Some archived cross-year runs only retained the final scores. Accept
    # additional evidence after checking the rerun reproduces the archive.
    if reference and (reference/"sites.csv").is_file() and (reference/"daily.csv").is_file():
        am,ar,aux,ad = load(reference)
        check(am==lm and ar==lr and aux.keys()==ls.keys(),panel,"Old replay roster changed")
        for sid,s in ls.items():
            rows = index(ld[sid],"day")
            rerun = index(ad[sid],"day")
            check(rows.keys()==rerun.keys(),panel,sid,"Old replay dates changed")
            for k in rows:
                for field in rows[k]:
                    check(rows[k][field]==rerun[k][field], panel,sid,k,field,"Old replay changed")
            for k,v in s.items():
                check(aux[sid].get(k)==v,panel,sid,k,"Old station decision changed")
        ls = aux
    rm,rr,rs,rd = load(after)
    check(lm==rm and lr==rr and ls.keys()==rs.keys(), panel,"Changed roster or eligibility")
    check(len(ls)==EXPECTED[panel],panel,"Unexpected station count",len(ls))
    result = []
    for sid in sorted(ls):
        old,new = ls[sid],rs[sid]
        left,right = [sorted(source[sid],key=lambda r:r["day"]) for source in (ld,rd)]
        check(len(left)==len(right)==60,panel,sid,"Wrong held-out sample")
        for l,r in zip(left,right):
            for field in FACTS:
                check(l.get(field)==r.get(field),panel,sid,l["day"],field,"Input changed")
            token = (sid,l["day"])
            check(token not in seen, panel,"Overlapping evaluation",token)
            seen.add(token)
        if changes is not None:
            changes.append(dict(panel=panel, aqs=sid, **day_changes(left, right)))
        matched = {}
        for k in ("review_global","review_fixed","key","control"):
            both = bool(old.get(k) and new.get(k))
            matched[k] = int(both)
            if both:
                ok = float(old[k])==float(new[k]) if k.startswith("review_") else old[k]==new[k]
                check(ok,panel,sid,k,"Frozen control changed",old[k],new[k])
        for label,s,rows in (("old",old,left),("new",new,right)):
            sums = measure(sid,s,rows)
            sums.update(controls_checked=matched["review_global"]*matched["review_fixed"],
                        fingerprint_checked=matched["key"],uniform_id_checked=matched["control"])
            result.append((panel,label,sid,s["verdict"],sums))
    return result


def aggregate(entries, scope, version):
    rows = [e for e in entries if e[1]==version]
    count = Counter()
    for e in rows:
        count.update(e[4])
    result = dict(scope=scope,version=version,panels=len({e[0] for e in rows}),
                  stations=len({e[2] for e in rows}))
    result.update({k:v for k,v in count.items() if not k.endswith(("_sse", "_sae"))})
    for k in ("background","idw","candidate","delivery"):
        result[k+"_mae"] = math.fsum(e[4][k+"_sae"] for e in rows)/count["days"]
        result[k+"_rmse"] = math.sqrt(math.fsum(e[4][k+"_sse"] for e in rows)/count["days"])
    return result


def save(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def routes(after, panels=PANELS):
    """Join the new replay to the actual file checks. Keep trial receipts separate."""
    rows = []
    for panel in panels:
        folder = after / panel
        _, _, approved, _ = load(folder)
        stages = index(read(folder / "stages.csv"), "aqs")
        files = [folder / name for name in ("exports.csv", "readback.csv") if (folder / name).exists()]
        check(len(files) <= 1, panel, "Ambiguous file receipts")
        receipts = index(read(files[0]), "aqs") if files else {}
        check({(k,) for k in approved} == stages.keys(), panel, "Unexpected stage roster")
        check({(k,) for k,r in approved.items() if flag(r["product"]) or flag(r["trial"])}
              == receipts.keys(), panel, "Wrong export roster")
        for sid, site in approved.items():
            stage = stages[sid,]
            receipt = receipts.get((sid,), {})
            if stage.get("route"):
                grouped = flag(stage["grouping_started"])
                check(grouped == (stage["route"] == "local_degradation"), panel, sid, "Bad trigger")
                if grouped:
                    check(stage.get("risk_axis") and stage.get("risk_candidate"), panel, sid, "Missing risk")
                else:
                    check(int(stage["groups"]) == 0 and stage["verdict"] != DYNAMIC,
                          panel, sid, "Unexpected grouping")
            check(site["verdict"] == stage["verdict"] and site["year"] == stage["year"]
                  and site["site"] == stage["site"], panel, sid, "Stage mismatch")
            if receipt:
                expected = "regime_product.nc" if flag(site["product"]) else "regime_trial.nc"
                check(receipt["artifact"] == expected and int(receipt["checked_rows"]) > 0
                      and int(receipt["replayed_rows"]) == int(receipt["checked_rows"]) + 60,
                      panel, sid, "Incorrect export receipt")
            data = dict(panel=panel, year=site["year"], aqs=sid)
            for k in ("route", "grouping_started", "uniform_candidate", "risk_axis", "risk_candidate",
                      "optimized","frozen","confirmation","confirmed_methods","screened_anchors",
                      "rescue","rescue_limit","rescue_feature","rescue_supported","rescue_qualified","rescue_vetoes"):
                data[k] = stage.get(k, "")
            data.update(review_global=site["review_global"], review_fixed=site["review_fixed"],
                        review_dynamic=site["review_dynamic"], three_way=stage["three_way"],
                        verdict=site["verdict"], product=site["product"], trial=site["trial"],
                        sealed_check=stage.get("sealed_check", "not_run"), key=site["key"])
            for k in ("artifact","checked_rows","replayed_rows","idw_impact","steps"):
                data[k] = receipt.get(k, "")
            rows.append(data)
    return rows


def run(before, after, *, out=None, strict=False, strict_controls=False, previous=None, reference=None,
        with_routes=False, history7=False):
    """Compare two complete replay directories, optionally supplementing older archives."""
    previous = previous or before
    selected = PANELS[:7] if history7 else PANELS
    seen, entries, pending, changes = set(), [], [], []
    for i,panel in enumerate(selected):
        old = (before if i<7 else previous)/panel
        new = after/panel
        if not all((root/file).is_file() for file in ("daily.csv","sites.csv") for root in (old,new)):
            pending.append(panel)
            continue
        entries.extend(compare(panel,old,new,seen,reference/panel if reference else None,
                               changes=changes if out else None))
    if pending:
        print("PENDING " + ", ".join(pending),file=sys.stderr)
        check(not strict,"Missing windows",pending)
    if not entries:
        return []
    summary = []
    scopes = [(p,(p,)) for p in selected] + [("history7",PANELS[:7])]
    if not history7:
        scopes.extend([("reserve2",PANELS[7:]),("all9",PANELS)])
    print("window    ver n/60d  days ctrls  bgRMSE candRMSE outRMSE   C:H/O/W   D:H/O/W  approved/dyn/multi/?")
    for label,panels in scopes:
        part = [e for e in entries if e[0] in panels]
        if not part:
            continue
        if any(p in pending for p in panels):
            label += "*"
        for ver in ("old","new"):
            row = aggregate(part,label,ver)
            summary.append(row)
            c = row["controls_checked"]
            check(not strict_controls or c == row["windows"] == row["fingerprint_checked"],
                  label, "Missing control scores or confirmation fingerprint")
            def risk(prefix):
                return "/".join(str(row[prefix+"_"+k]) for k in ("high_severe","ordinary_severe","ordinary_worse"))
            print(f'{label:<10} {ver} {row["windows"]:4} {row["days"]:5} {c:5} '
                  f'{row["background_rmse"]:.5f} {row["candidate_rmse"]:.5f} {row["delivery_rmse"]:.5f} '
                  f'{risk("candidate"):>10} {risk("delivery"):>9}  '
                  f'{row["products"]}/{row["dynamic_products"]}/{row["delivery_multiple"]}/{row["delivery_unknown"]}')
    if out:
        out.mkdir(parents=True,exist_ok=True)
        save(out/"summary.csv",summary)
        details=[]
        for panel,ver,sid,verdict,counts in entries:
            details.append(dict(aqs=sid,verdict=verdict,**aggregate([(panel,ver,sid,verdict,counts)],panel,ver)))
        save(out/"stations.csv",details)
        save(out/"day_changes.csv", changes)
        if with_routes:
            save(out/"routes.csv", routes(after, selected))
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--previous", type=Path, help="Old extra windows if stored separately")
    parser.add_argument("--reference", type=Path, help="Supplement old evidence from an exact rerun")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--history7", action="store_true", help="Audit only the first seven panels, excluding back5 and back6")
    parser.add_argument("--with-routes", action="store_true", help="Check and export stage logs and receipts for selected panels")
    parser.add_argument("--strict",action="store_true",help="Fail on any missing window")
    parser.add_argument("--strict-controls",action="store_true",help="Require both frozen scores at every site")
    run(**vars(parser.parse_args()))
