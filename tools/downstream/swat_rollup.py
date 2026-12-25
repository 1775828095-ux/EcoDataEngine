"""Build figures and audit tables for a locked expansion plus both frozen pilots."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import numpy as np

from swat_comparison import collect, monthly_chart
from swat_expand import check_frozen, request_id, targets
from swat_impact import exposure
from swat_effects import joint_effects, write_diagnostics
from swat_native import digest
from swat_plot import ARMS, INK, MUTED, hydrographs, load_cases, plot_deltas
from swat_weather import COHORTS

TABLES = ["cases", "differences", "metrics", "exposure", "evidence", "months",
          "runs", "upstream_proxy", "weather_review"]
TEXT = {k: str for k in ("huc","site","station_id","huc8","zone","station_huc12","project_huc12")}


def verify(out, binding):
    files = json.loads((out/"complete.json").read_bytes())
    if set(files) != {name+".csv" for name in TABLES}:
        raise ValueError("Incomplete result bundle")
    for name, sha in files.items():
        if digest(out/name) != sha:
            raise ValueError(f"Changed result file {out/name}")
    cases = pd.read_csv(out/"cases.csv", dtype=TEXT)
    site, comid, channel = binding
    if (len(cases) != 1 or cases.station_id.iloc[0] != site or cases.huc8.iloc[0] != out.name
            or cases.channel.iloc[0] != channel or cases.comid.iloc[0] != comid):
        raise ValueError("Changed gauge identity")


def validate_counts(tables, n):
    cases = tables["cases"]
    if len(cases) != n or not cases.station_id.is_unique or not cases.huc8.is_unique:
        raise ValueError("Duplicate or missing gauge")
    if not cases.year.eq(2019).all() or not cases.external_recalls.eq(0).all():
        raise ValueError("Unexpected simulation scope")
    m, evidence, runs = tables["metrics"], tables["evidence"], tables["runs"]
    if (len(m) != n*5 or not m.groupby("huc").arm.apply(lambda x:set(x)==set(ARMS)).all()
            or not m.max_rain_error_mm.between(0,.00051).all()
            or not evidence.exit.eq(0).all() or not runs.exit.eq(0).all()):
        raise ValueError("Missing controls or readback failure")
    cols = ["huc","site","arm","run"]
    if (m.duplicated(cols[:3]).any() or evidence.duplicated(cols[:3]).any()
            or set(map(tuple,m[cols].values)) != set(map(tuple,evidence[cols].values))):
        raise ValueError("Unverified simulation arm")
    observed = set(zip(m.huc,m.run))
    native = runs[runs.arm!="original"]
    if observed != set(zip(native.huc,native.arm)) or len(observed)!=len(native):
        raise ValueError("Solve receipts disagree with scored runs")
    counts = m.pivot(index="huc",columns="arm",values="n")
    expected = cases.set_index("huc8").eligible_days.reindex(counts.index)
    if not counts.eq(expected,axis="index").all().all():
        raise ValueError("Unmatched eligible days")


def case_table(tables):
    scores = tables["metrics"].pivot(index="huc",columns="arm",values="rmse")
    paired = tables["exposure"].merge(scores.add_prefix("rmse_"),on="huc",validate="1:1")
    for key in ("single","fixed","uniform","candidate"):
        paired["delta_"+key] = paired.rmse_delivered - paired["rmse_"+key]
    paired["supported_zones"] = paired.zones - paired.unsupported
    paired["upstream_support"] = paired.huc.map(tables["upstream_proxy"].set_index("huc").with_reference)
    if paired.upstream_support.isna().any() or (paired.upstream_support > paired.supported_zones).any():
        raise ValueError("Unverified proxy coverage")
    return paired


def comparison_with_single(basins):
    """Paired input-policy effects. Never use these diagnostics to reselect a policy."""
    rows = basins[["huc","site","exposure"]].copy()
    for arm in ("fixed","uniform","candidate","delivered"):
        delta = basins["rmse_"+arm] - basins.rmse_single
        rows["delta_"+arm] = delta
        rows["class_"+arm] = np.where(delta.abs()<1.e-9,"tie",
                                       np.where(delta<0,"better","worse"))
    return rows


def check_evidence(tables):
    """Check observation, channel, exposure and monthly denominators independently."""
    cases = tables["cases"].set_index("huc8")
    ev, runs = tables["evidence"], tables["runs"]
    meta = cases.reindex(ev.huc)
    if (meta.isna().any().any()
            or not np.array_equal(meta[["station_id","channel","comid"]].values,
                                  ev[["site","channel","comid"]].values)
            or not ev.groupby("huc").observations_sha256.nunique().eq(1).all()
            or ev.engine_sha256.nunique() != 1):
        raise ValueError("Observation, engine or reach mismatch")
    actual = runs.rename(columns={"arm":"run"})
    joined = ev.merge(actual,on=["huc","run"],validate="m:1",how="left")
    if (not joined.log_sha256_x.eq(joined.log_sha256_y).all()
            or not joined.start.eq(2016).all() or not joined.end.eq(2019).all()
            or not joined.annual_rows.eq(4).all()):
        raise ValueError("Simulation record mismatch")
    zones = tables["weather_review"]
    if zones.duplicated(["huc","zone"]).any():
        raise ValueError("Repeated weather zone")
    metrics = tables["metrics"]
    zone_counts = zones.groupby("huc").size().reindex(metrics.huc)
    if not np.array_equal(365*zone_counts.values, metrics.checked_rain_days.values):
        raise ValueError("Missing days in weather readback")
    exposures = tables["exposure"].set_index("huc")
    delivery = metrics[metrics.arm.eq("delivered")].set_index("huc")
    if (not exposures.index.is_unique or set(exposures.index) != set(cases.index)
            or not exposures.site.eq(cases.station_id.reindex(exposures.index)).all()):
        raise ValueError("Unmatched exposure rows")
    for huc, local in zones.groupby("huc"):
        result = delivery.loc[huc]
        observed = exposure(local,int(result.changed_flow_days))
        if (any(exposures.loc[huc,key]!=value for key,value in observed.items())
                or result.changed_rain_days!=observed["written"]
                or result.upstream_changes!=observed["upstream"]):
            raise ValueError(f"Exposure and readback differ for {huc}")
    months = tables["months"]
    if (months.duplicated(["huc","month"]).any() or
            not months.groupby("huc").month.apply(lambda g: sorted(g)==list(range(1,13))).all()
            or not months.groupby("huc").eligible.sum().sort_index().equals(cases.eligible_days.sort_index())):
        raise ValueError("Invalid monthly calendar or observed-day counts")
    scores = metrics.pivot(index="huc",columns="arm",values="rmse")
    for arm in ARMS:
        data = months["rmse_"+arm]
        if not np.isfinite(data).equals(months.eligible.gt(0)):
            raise ValueError("Missing monthly RMSE or score on missing observations")
        pooled = ((data**2*months.eligible).groupby(months.huc).sum()/cases.eligible_days)**.5
        np.testing.assert_allclose(pooled.loc[scores.index], scores[arm], atol=2.e-8,rtol=0)


def compare_inputs(tables):
    """One proxy and one flow result per basin/control, retaining missing references."""
    proxies = tables["upstream_proxy"]
    paired = tables["differences"].merge(proxies, on="huc", validate="m:1")
    frames = []
    for control, rows in paired.groupby("control", sort=False):
        delta = rows.proxy_rmse_delivered - rows["proxy_rmse_"+control]
        if not np.isfinite(delta).equals(rows.zone_days.gt(0)):
            raise ValueError("Proxy scores inconsistent with reference coverage")
        # Both source columns are published to six decimals. No finer inference.
        tag = np.select([delta.isna(), delta.lt(0), delta.gt(0)],
                        ["no_reference","better","worse"],default="tie")
        frames.append(rows[["huc","site","control","zone_days","delta_rmse",
                            "rmse_class","delta_abs_peak_error","delta_abs_lag"]]
                      .assign(delta_rain_proxy_mm=delta, rain_class=tag))
    return pd.concat(frames,ignore_index=True)


def audit(output, n=30):
    """Recheck published summaries without downloading restricted raw series."""
    def read(name):
        return pd.read_csv(output/(name+".csv"),dtype=TEXT)
    tables = {name:read(name) for name in TABLES}
    validate_counts(tables,n)
    check_evidence(tables)
    recorded = tables["differences"].set_index(["huc","control"]).sort_index()
    scores = tables["metrics"].pivot(index="huc", columns="arm",values="rmse")
    deltas = scores.drop(columns="delivered").rsub(scores.delivered,axis="index").stack()
    deltas.index.names = ["huc","control"]
    if not recorded.index.equals(deltas.sort_index().index):
        raise ValueError("Missing or repeated control")
    deltas = deltas.reindex(recorded.index)
    np.testing.assert_allclose(recorded.delta_rmse,deltas,rtol=0,atol=1.e-9)
    labels = np.where(deltas.abs()<1.e-9,"tie",np.where(deltas<0,"better","worse"))
    if not np.array_equal(recorded.rmse_class, labels):
        raise ValueError("Inconsistent control outcome")
    comparisons = compare_inputs(tables)
    pd.testing.assert_frame_equal(comparisons,read("rain_vs_flow"),check_dtype=False,
                                  rtol=0,atol=1.e-9)
    reconstructed = pd.crosstab(comparisons.control,comparisons.rmse_class).reindex(
        columns=["better","tie","worse"],fill_value=0)
    pd.testing.assert_frame_equal(reconstructed,read("paired_counts").set_index("control"),
                                  check_names=False)
    matched = comparisons[comparisons.control.eq("single")].merge(
        tables["exposure"],on=["huc","site"],validate="1:1")
    by_group = pd.crosstab(matched.exposure,matched.rmse_class).reindex(
        columns=["better","tie","worse"],fill_value=0)
    pd.testing.assert_frame_equal(by_group,read("by_exposure").set_index("exposure"),
                                  check_names=False)
    pd.testing.assert_frame_equal(case_table(tables),read("basins"),check_dtype=False,
                                  rtol=0,atol=1.e-9)
    pd.testing.assert_frame_equal(comparison_with_single(case_table(tables)),read("vs_single"),
                                  check_dtype=False,rtol=0,atol=1.e-9)
    joint_effects(tables["metrics"], tables["exposure"], comparisons)
    return comparisons


def build(work, pilot, output, *, incomplete=False, plot=True):
    directory = work/"expand"
    chosen = sorted([json.loads(p.read_bytes()) for p in (directory/"locked").glob("*.json")],
                    key=lambda r:r["order"])
    if not chosen or [r["order"] for r in chosen] != list(range(1,len(chosen)+1)):
        raise ValueError("Missing or ambiguous enrollment order")
    if not incomplete and len(chosen) != 24:
        raise ValueError("Need 24 additional HUC8s to report 30")
    roots = {"mo": pilot, "mn": pilot/"north"}
    cohorts = dict(COHORTS)
    completed = []
    for record in chosen:
        h = record["huc"]
        binding = check_frozen(work,h)
        source = directory/"results"/h
        if incomplete and not (source/"complete.json").exists():
            continue
        verify(source, binding)
        roots[h] = source
        cohorts[h] = {h:binding}
        completed.append(record)
    if not completed:
        raise ValueError("No new completed cases")
    table = {key:pd.concat([pd.read_csv(root/(key+".csv"), dtype=TEXT)
                            for root in roots.values()], ignore_index=True) for key in TABLES}
    n = 6+len(completed)
    validate_counts(table,n)
    check_evidence(table)
    monthly, deltas = collect(roots, cohorts)
    controls = table["differences"].merge(deltas,on=["huc","site","control"],validate="1:1")
    if len(controls)!=4*n or not controls.rmse_class.eq(controls.outcome).all():
        raise ValueError("Inconsistent outcome labels")
    np.testing.assert_allclose(controls.delta_rmse_x,controls.delta_rmse_y,atol=1e-9,rtol=0)
    totals = (controls.groupby(["control","outcome"]).size().unstack(fill_value=0)
              .reindex(columns=["better","tie","worse"],fill_value=0))
    routed = controls[controls.control.eq("single")].merge(
        table["exposure"], on=["huc","site"],validate="1:1")
    if len(routed)!=n or not totals.sum(axis=1).eq(n).all():
        raise ValueError("Missing exposure or comparison")
    cohorts_daily = []
    if plot:
        for root in roots.values():
            cohorts_daily.extend(load_cases(work,root))
    output.mkdir(parents=True, exist_ok=True)
    for name, df in table.items():
        df.to_csv(output/(name+".csv"),index=False,lineterminator="\n")
    basins = case_table(table)
    basins.to_csv(output/"basins.csv",index=False,float_format="%.9f",lineterminator="\n")
    comparison_with_single(basins).to_csv(output/"vs_single.csv",index=False,
                                           float_format="%.9f",lineterminator="\n")
    hashes = table["evidence"][["huc","observations_sha256"]].drop_duplicates()
    enrolled = pd.DataFrame(completed).merge(hashes,on="huc",validate="1:1")
    if len(enrolled) != len(completed):
        raise ValueError("Missing USGS observation identity")
    enrolled["channels_sha256"] = [request_id(targets(work,h)) for h in enrolled.huc]
    enrolled.to_csv(output/"enrollment.csv",index=False,lineterminator="\n")
    requests = []
    for case in completed:
        h = case["huc"]
        for s,c,i in json.loads((directory/"requests"/(h+".json")).read_bytes()):
            requests.append(dict(huc=h,site=s,comid=c,channel=i,scored=int(case["site"]==s)))
    pd.DataFrame(requests).to_csv(output/"requested_channels.csv",index=False,lineterminator="\n")
    compare_inputs(table).to_csv(output/"rain_vs_flow.csv",index=False,float_format="%.9f",lineterminator="\n")
    totals.to_csv(output/"paired_counts.csv",lineterminator="\n")
    breakdown = pd.crosstab(routed.exposure,routed.outcome).reindex(
        columns=["better","tie","worse"],fill_value=0)
    breakdown.to_csv(output/"by_exposure.csv",lineterminator="\n")
    audit(output,n)
    write_diagnostics(output,output,work)
    print("HUC8", n, "eligible", routed.eligible.sum(), "runs",len(table["runs"]))
    print(totals.to_string(),breakdown.to_string(),sep="\n")
    if plot:
        with mpl.rc_context({"font.family":["Microsoft YaHei","DejaVu Sans"],"text.color":INK,
                             "axes.titlecolor":INK,"axes.labelcolor":MUTED,
                             "svg.hashsalt":"nam-extension-2019","svg.fonttype":"path"}):
            cases = [(h,site,g.set_index("control").delta_rmse)
                     for (h,site),g in deltas.groupby(["huc","site"],sort=False)]
            plot_deltas(cases,output/"rmse_changes.svg")
            monthly_chart(monthly,output)
            for j in range(0,n,6):
                part = output/f"series-{1+j//6:02}"
                part.mkdir(exist_ok=True)
                hydrographs(cohorts_daily[j:j+6],part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--audit",action="store_true",help="Check full summary tables without raw inputs")
    parser.add_argument("--pilot",type=Path,default=Path("docs/validation/downstream/swat"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--incomplete",action="store_true",help="Explicit partial checkpoint")
    parser.add_argument("--tables-only",action="store_true")
    parser.add_argument("--diagnostics",type=Path,help="Write paired reports from --audit. Add --work for high flows.")
    args = parser.parse_args()
    if args.diagnostics and not args.audit:
        parser.error("--diagnostics requires --audit")
    if args.audit:
        records = audit(args.out)
        if args.diagnostics:
            write_diagnostics(args.out,args.diagnostics,args.work)
        print(pd.crosstab([records.control,records.rain_class],records.rmse_class))
    elif args.work is None:
        parser.error("--work is required when rebuilding summaries")
    else:
        build(args.work,args.pilot,args.out,incomplete=args.incomplete,plot=not args.tables_only)
