"""Freeze hourly comparison endpoints from the same 2018/2019 AirData archives."""
import argparse
import json
import pandas as pd
from pathlib import Path
if __package__:
    from . import camx_ozone as aqs
    from . import cmaq_ozone_windows as cmaq
    from . import tx19_holdout as tx
else:
    import camx_ozone as aqs
    import cmaq_ozone_windows as cmaq
    import tx19_holdout as tx

HERE=cmaq.HERE.parent
STARTS = {ts.strftime("%Y%m"): ts for ts in cmaq.WINDOWS}
STARTS.update({d.replace("-","")[:6]:pd.Timestamp(d+"T06:00:00Z") for d in tx.STARTS.values()})
SHA = {2018:json.loads((HERE/"cmaq4/aqs.json").read_bytes())["sha256"],2019:tx.SHA}


def prepare(cache, source18, source19):
    cache.mkdir(exist_ok=True, parents=True)
    for year, path in ((2018,source18),(2019,source19)):
        if aqs.digest(path)!=SHA[year]:
            raise ValueError("AQS archive identity changed")
        data=aqs.clean(aqs.read_texas(path, year=year)[0],year=year)
        coverage=[]
        for key,t in STARTS.items():
            if t.year!=year: continue
            frames=data[data.start_utc.between(t,t+pd.Timedelta(days=1),inclusive="left")]
            counts=frames.query("role == 'holdout'").groupby("site").size().to_dict()
            if year==2019:
                base=pd.read_csv(HERE/"tx19/coverage.csv")
                want=base[base.case=="TX19-"+t.strftime("%m%d")].set_index("site").usable_hours.to_dict()
            else:
                base=pd.read_csv(HERE/"cmaq4/aqs_hours.csv")
                want=base[(base.role=="holdout")&(base.start==t.isoformat())].set_index("site").hours.to_dict()
            if {k:v for k,v in want.items() if v}!=counts:
                raise ValueError("AQS panel changed")
            print(key,len(frames),sum(counts.values()),flush=True)
            coverage.append(frames)
        pd.concat(coverage).to_csv(cache/f"aqs{year}.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","source18","source19"):cli.add_argument(name,type=Path)
    prepare(**vars(cli.parse_args()))
