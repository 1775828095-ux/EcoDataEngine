"""Frozen stations in earlier, non-overlapping July-June windows (not new stations)."""
import pandas as pd


def shifted(root, dest):
    from pm25_midyear8 import ROOT, match, read_monitor
    from pm25_fresh8 import archives

    paths, versions = archives(root)
    roster = pd.concat([pd.read_csv(ROOT/panel/"roster.csv").assign(panel=panel)
                        for panel in ("known","reserve")],ignore_index=True)
    if roster.aqs.nunique()!=378 or len(roster)!=378:
        raise ValueError("Changing the panel is not supported")
    roster["test_year"]=roster.year-2
    previous=None
    details=[]
    for year in range(2010,2024):
        current=read_monitor(paths[year],year,roster.aqs,versions[year])
        if previous is not None:
            combined=pd.concat([previous,current],ignore_index=True)
            frames=[]
            for (pool,index),group in roster[roster.test_year==year].groupby(["panel","site"]):
                trial, reason = match(combined,group,year,index)
                target=group.loc[group.role=="target"].iloc[0]
                details.append(dict(year=year,panel=pool,original_year=year+2,original_site=index,
                                aqs=f"{target.aqs:09d}",included=trial is not None,detail=reason))
                if trial is not None:
                    if trial.grid_time.iloc[-1]>=pd.Timestamp(year+1,7,1):
                        raise ValueError("Overlapping observations")
                    details[-1].update(paired=len(trial), test_start=trial.grid_time.iloc[-60].date(),
                                       test_end=trial.grid_time.iloc[-1].date())
                    frames.append(trial)
            yield year,frames,{}
        previous=current
    if len(details)!=126:
        raise ValueError("Missing station cohort")
    pd.DataFrame(details).to_csv(dest/"coverage.csv",index=False,lineterminator="\n")
