"""Apply the existing EPA station protocol to a July-June retrospective window."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm8"


def read_monitor(file, year, targets, expected):
    from pm25_unused7 import digest
    if digest(file) != expected:
        raise ValueError(f"EPA archive changed for {year}")
    fields = ["State Code","County Code","Site Num","Parameter Code","Sample Duration","Datum",
              "Pollutant Standard","Units of Measure","Event Type","Observation Percent",
              "Arithmetic Mean","Date Local","POC","Latitude","Longitude","Method Name"]
    chunks = []
    for rows in pd.read_csv(file,usecols=fields,keep_default_na=False,chunksize=50000,low_memory=False):
        ids = rows["State Code"]*10000000+rows["County Code"]*10000+rows["Site Num"]
        keep = (ids.isin(targets) & rows["Parameter Code"].eq(88101)
                & rows["Sample Duration"].eq("24-HR BLK AVG") & rows.Datum.eq("WGS84")
                & rows["Pollutant Standard"].eq("PM25 24-hour 2012")
                & rows["Units of Measure"].eq("Micrograms/cubic meter (LC)")
                & rows["Event Type"].isin(["None","Included"])
                & rows["Observation Percent"].eq(100) & rows["Arithmetic Mean"].ge(0))
        part = rows.loc[keep].copy()
        part["aqs"] = ids[keep]
        chunks.append(part)
    data = pd.concat(chunks, ignore_index=True)
    data["date"] = pd.to_datetime(data["Date Local"])
    if not data.date.dt.year.eq(year).all():
        raise ValueError("Unexpected EPA dates")
    return data


def match(data, roster, year, site):
    return match_period(data, roster, f"{year-1}-07-01", f"{year}-06-30", site)


def match_period(data, roster, start, end, site, *, donor_layout=None):
    triples = roster.set_index("role").loc[["target","first","second"]]
    if triples.aqs.nunique()!=3:
        raise ValueError("Repeated donor")
    streams, monitors = [], []
    for role,r in triples.iterrows():
        rows = data.loc[(data.aqs==r.aqs)&data.date.between(start, end)]
        rows = rows[~rows.duplicated(["POC","date"],keep=False)]
        by = rows.groupby("POC",sort=True)
        valid = by[["Latitude","Longitude","Method Name"]].nunique().eq(1).all(axis=1)
        count = by.size()
        eligible = count[valid & count.ge(290)].sort_values(ascending=False,kind="stable")
        if eligible.empty:
            return None, role+"_coverage_or_method"
        monitor = eligible.index[0]
        obs = rows.loc[rows.POC.eq(monitor)]
        xy = obs[["Latitude","Longitude"]].iloc[0].to_numpy(float)
        if not np.allclose(xy, [r.latitude,r.longitude], rtol=0,atol=1e-8):
            return None, role+"_position"
        streams.append(obs.set_index("date")["Arithmetic Mean"])
        monitors.append(str(monitor))
    table = pd.concat(streams,axis=1,join="inner").sort_index()
    if len(table)<250 or table.iloc[:60,1].sum()<=0:
        return None, "common_days_or_zero_fit"
    lat,lon = np.deg2rad(triples[["latitude","longitude"]].to_numpy()).T
    h = np.sin((lat[1:]-lat[0])/2)**2 + np.cos(lat[0])*np.cos(lat[1:])*np.sin((lon[1:]-lon[0])/2)**2
    km = 12742*np.arcsin(np.sqrt(h))
    if not (.5<=km[0]<=km[1]<=100):
        raise ValueError("Donor order or distance changed")
    weights = km**-2
    truth, raw, other = table.to_numpy().T
    donors = table.iloc[:,1:].to_numpy()
    if donor_layout is not None:
        # The original pivot may be row- or column-major. Preserve its
        # multiplication order for bitwise reproduction of the pinned IDW.
        if donor_layout not in ("C", "F"):
            raise ValueError("Unknown donor array order")
        donors = np.asarray(donors, order=donor_layout)
    frame = pd.DataFrame(dict(station=str(site),grid_time=table.index,observed=truth,background=raw,
        latitude=triples.iloc[0].latitude, longitude=triples.iloc[0].longitude,
        idw=donors@(weights/weights.sum()),disagreement=np.abs(raw-other)))
    frame.attrs.update(pollutant="PM25",sites=[(int(r.aqs),(r.latitude,r.longitude)) for r in triples.itertuples()])
    return frame, "|".join(monitors)


def run(prior,extra,historical,earlier,dest, *, years_back=0):
    from pm25_days7 import diagnostic
    from unittest.mock import patch
    from pm25_replay6 import evaluate_arm, paired_regimes
    from pm25_replay8 import group_trace, local_trace

    original = paired_regimes.evaluate
    stages, receipts = [], []

    def capture(*args, **kwargs):
        report, artifact = original(*args, **kwargs)
        stage = group_trace(year, site, target, report)
        stages.append(stage)
        scores = report["three_way_confirmation"]
        record.update(review_global=scores["global_best"]["RMSE"], review_fixed=scores["fixed_stratum"]["RMSE"],
                      review_dynamic=scores["dynamic_regime"]["RMSE"], key=report["confirmation_fingerprint"],
                      confirmed_methods=stage["confirmed_methods"])
        _, receipt = local_trace(frame, report, artifact, args[1], args[3])
        if receipt:
            receipts.append(receipt)
        return report, artifact
    dest.mkdir(parents=True,exist_ok=False)
    roster = pd.concat([pd.read_csv(ROOT/panel/"roster.csv").assign(panel=panel)
                        for panel in ("known","reserve")],ignore_index=True)
    if years_back not in range(7):
        raise ValueError("Only predefined retrospective windows are allowed")
    # Retrospective stress tests use the same triples one to six years earlier.
    # No date in that period overlaps either original evaluation window
    # for the same triple. Never search for a year yielding a better score.
    if years_back:
        roster.year -= years_back
    versions = {}
    for panel in ("known","repeat"):
        versions.update({int(k):v["sha256"] for k,v in json.loads((ROOT/panel/"sources.json").read_bytes()).items()})
    previous, day_tables, sites = None, [], []
    if years_back:
        for t in roster[(roster.role == "target") & (roster.year < 2013)].itertuples():
            sites.append(dict(panel=t.panel, year=t.year, site=t.site, aqs=f"{t.aqs:09d}",
                              included=False, detail="outside_pinned_archives"))
    for year in range(2012,2026-years_back):
        folder = prior if year>=2022 else extra if year>=2018 else historical if year>=2013 else earlier
        current = read_monitor(folder/f"daily_88101_{year}.zip",year,roster.aqs,versions[year])
        if previous is not None:
            data = pd.concat([previous,current],ignore_index=True)
            for (panel,site), group in roster.loc[roster.year==year].groupby(["panel","site"]):
                target = int(group.loc[group.role=="target","aqs"].item())
                frame, info = match(data,group,year,site)
                record = dict(panel=panel,year=year,site=site,aqs=f"{target:09d}",included=frame is not None,detail=info)
                sites.append(record)
                if frame is None:
                    continue

                def post(held, candidate, assignments, tree, delivered):
                    table = diagnostic(frame,year,site,held,candidate,assignments)
                    table["panel"] = panel
                    table["delivered"] = table.candidate if delivered else table.background
                    table["product"] = bool(delivered)
                    day_tables.append(table)

                with patch.object(paired_regimes, "evaluate", capture):
                    _, (result,) = evaluate_arm([frame],"auto","combined",trace=post)
                record.update(days=len(frame), last_fit=frame.grid_time.iloc[59].date(),
                              confirm=frame.grid_time.iloc[-120].date(), first_test=frame.grid_time.iloc[-60].date(),
                              last_test=frame.grid_time.iloc[-1].date(),verdict=result["verdict"],
                              product=result["product"],trial=result["trial"],origin=result["origin"])
        print(year, len(sites),len(day_tables),flush=True)
        previous = current
    if len(sites)!=126:
        raise ValueError("Incomplete roster")
    if len(stages) != len(day_tables):
        raise ValueError("Missing frozen policy records")
    pd.DataFrame(stages).to_csv(dest/"stages.csv", index=False, lineterminator="\n")
    if receipts:
        pd.DataFrame(receipts).to_csv(dest/"readback.csv", index=False, lineterminator="\n")
    pd.DataFrame(sites).to_csv(dest/"sites.csv",index=False,lineterminator="\n")
    pd.concat(day_tables).to_csv(dest/"daily.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","extra","historical","earlier","dest"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--years-back", type=int, choices=range(7), default=0,
                     help="Shift every fixed triple back by the same number of years")
    run(**vars(cli.parse_args()))
