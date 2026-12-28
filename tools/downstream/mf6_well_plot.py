"""Plot NC-144 mean head against the single frozen steady-state baseline."""
import argparse
import csv
import json
from pathlib import Path

if __package__:
    from . import mf6_independent_well as well
else:
    import mf6_independent_well as well


def main(work, evidence):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    report = json.loads((evidence/"verification.json").read_bytes())
    if any(well.base.sha(work/k) != v for k,v in report["sha256"].items()):
        raise ValueError("Different USGS data snapshot")
    site = json.loads((work/"site.json").read_bytes())
    data = json.loads((work/"daily.nc.json").read_bytes())
    if well.daily(data, site["geometry"]) != report["daily"]:
        raise ValueError("Unexpected aggregate")
    frame = pd.DataFrame([x["properties"] for x in data["features"]])
    frame = frame[(frame["approval_status"]=="Approved") & (frame.statistic_id=="00003")
                  & frame.qualifier.map(lambda q: q in (None, []))].copy()
    frame.index = pd.to_datetime(frame.time)
    monthly = (report["well"]["land_m"] - frame.value.astype(float)*well.FT).resample("MS").mean()
    lon,lat = site["geometry"]["coordinates"]
    head = report["simulated_head_m"]
    measured = report["observed_head_m"]
    with (evidence/"paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["case","site","longitude","latitude","datum","n_days","mean_head_m",
                         "steady_head_m","bias_m","rmse_m","fusion_pairs"])
        writer.writerow(["HUC06",well.SITE,lon,lat,"NAVD88",len(frame),measured,
                         head,head-measured,abs(head-measured),0])
    fig, ax = plt.subplots(figsize=(10, 3.9), layout="constrained")
    ax.plot(monthly.index, monthly, color="#5294AE", lw=1, label="Observed monthly mean")
    ax.axhline(measured,color="#005A50",lw=1.6,label=f"Observed period mean   {measured:.3f} m")
    ax.axhline(head,color="#A5481A",lw=1.8,ls="--",label=f"Simulated steady head   {head:.3f} m")
    ax.set_title("HUC06   /   NC-144     •     One independent well, 1985–2015",
                 loc="left", weight="bold", pad=14)
    ax.set_ylabel("Head (m, NAVD88)")
    ax.set_xlim(monthly.index[0], monthly.index[-1])
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", color="#D4E1E6", lw=.6)
    ax.legend(loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.10),fontsize=9)
    fig.savefig(evidence/"nc144.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("evidence", type=Path)
    main(**vars(cli.parse_args()))
