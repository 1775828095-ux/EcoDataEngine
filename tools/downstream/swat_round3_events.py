"""Read archived LSU fluxes at observed and simulated peaks without searching for a lag."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_calendar_report import check_pairs
from swat_native import digest, ENGINE
from swat_results import discharge_path, flow, metrics, upstream
from swat_round3 import OLD

FOLDER = OLD.parents[1]/"followup"
FLUX = ("precip","snofall","snomlt","surq_gen","latq","wateryld")
ARMS = ("single","delivered")


def flux_windows(path, zones, centers):
    """Totals from day −6 through day 0. Average over upstream HUC12s, with equal weights."""
    keys = {name:pd.date_range(end=day, periods=7).date for name,day in centers.items()}
    dates = set().union(*keys.values())
    wanted = {(d.year,d.timetuple().tm_yday):d for d in dates}
    entries = {}
    with path.open(encoding="ascii") as f:
        next(f)
        header = next(f).split()
        if (header[:7] != ["jday","mon","day","yr","unit","gis_id","name"]
                or tuple(header[7:13]) != FLUX or next(f).split()[:6] != ["mm"]*6):
            raise ValueError("Unexpected LSU header or units")
        for line in f:
            if not line.strip():
                continue
            r = line.split(None,13)
            d = wanted.get((int(r[3]),int(r[0])))
            if d is None:
                continue
            zone = r[6].removeprefix("sub_")
            if zone not in zones:
                continue
            if date(d.year,int(r[1]),int(r[2])) != d or (d,zone) in entries:
                raise ValueError("Wrong calendar date or duplicated upstream unit")
            entries[d,zone] = list(map(float,r[7:13]))
    if (not zones or len(entries) != len(dates)*len(zones)
            or not np.isfinite(list(entries.values())).all()):
        raise ValueError("Incomplete LSU window")
    return {name:np.sum([entries[d,z] for d in days for z in sorted(zones)],axis=0)/len(zones)
            for name,days in keys.items()}


def event_rows(archive, prior, old):
    year, h, site = int(old.year), old.huc, old.site
    period = OLD.parent/"calendar"/str(year)
    work = prior/("independent" if year == 2014 else "replay")
    folder = work/"swat"/h
    lock = json.loads((folder/"flow-input.json").read_bytes())
    if lock["year"] != year or lock["binding"][0] != site:
        raise ValueError("Changed event or gauge")
    _, comid, channel = lock["binding"]
    gauge = work/"usgs"/f"{site}.{year}.csv"
    meta = json.loads(gauge.with_suffix(".reach.json").read_bytes())
    if (meta["huc8"],meta["station_id"],int(meta["comid"]),meta["channel"]) != (h,site,comid,channel):
        raise ValueError("Changed gauge binding")
    pairs = pd.read_csv(folder/"pairs.csv",index_col="date",parse_dates=["date"])
    matched = check_pairs(pairs,gauge,site,year)
    flags = pd.read_csv(gauge,index_col="date",parse_dates=["date"],keep_default_na=False)
    signed = {arm:metrics(matched.observed,matched[arm]) for arm in ARMS}
    delta = signed["delivered"]["rmse"]-signed["single"]["rmse"]
    peak = abs(signed["delivered"]["peak_error_m3s"])-abs(signed["single"]["peak_error_m3s"])
    np.testing.assert_allclose([delta,peak],[old.delta_rmse,old.delta_abs_peak],rtol=1e-8,atol=1e-9)
    if delta >= 0 or peak <= 0 or len(matched) != old.eligible:
        raise ValueError("Not an archived RMSE gain with peak loss")
    centers = {"observed":matched.observed.idxmax(),"simulated":matched.single.idxmax()}
    if (matched.delivered.idxmax() != centers["simulated"]
            or str(centers["observed"].date()) != old.observed_peak_date
            or str(centers["simulated"].date()) != old.single_peak_date
            or old.single_peak_date != old.delivered_peak_date):
        raise ValueError("Peak date changed")
    ledger = pd.read_csv(period/"receipts.csv",dtype={"huc":str,"site":str})
    weather = pd.read_csv(period/"zone_audit.csv",dtype={"huc":str,"zone":str})
    zones = set(weather.loc[weather.huc.eq(h) & weather.connected.eq(1),"zone"])
    led = ledger.loc[ledger.huc.eq(h) & ledger.site.eq(site)]
    fluxes = {}
    for arm in ARMS:
        item, = led.loc[led.arm.eq(arm)].itertuples()
        root = (archive/"swat"/h if arm in lock["controls"] else folder)/item.run
        balance = root/"lsunit_wb_day.txt"
        if (item.exit != 0 or item.engine_sha256 != ENGINE
                or item.channel != channel or item.comid != comid
                or digest(gauge) != item.observations_sha256
                or digest(discharge_path(root,comid,channel)) != item.flow_sha256
                or digest(balance) != item.LSU_sha256 or upstream(root,channel) != zones):
            raise ValueError("Different model output or spatial support")
        daily = flow(root,comid,channel,meta["name"],year=year).loc[str(year)]
        pd.testing.assert_series_equal(daily,pairs[arm],check_names=False,check_freq=False,
                                       rtol=1e-12,atol=1e-12)
        fluxes[arm] = flux_windows(balance,zones,centers)
    for name,day in centers.items():
        detail = dict(year=year,huc=h,site=site,anchor=name,date=day.date(),zones=len(zones),
                      lag_days=(centers["simulated"]-centers["observed"]).days,
                      eligible_days_in_window=int(pairs.eligible.loc[day-pd.Timedelta(days=6):day].sum()),
                      observed_flow=matched.at[day,"observed"])
        for arm in ARMS:
            detail[arm+"_flow"] = matched.at[day,arm]
            all_days = pairs[arm].idxmax()
            detail[arm+"_all_days_peak"] = all_days.date()
            detail[arm+"_all_days_eligible"] = int(flags.at[all_days,"eligible"])
            detail[arm+"_all_days_flag"] = flags.at[all_days,"qualifier"]
            if flags.at[all_days,"eligible"] and all_days != centers["simulated"]:
                raise ValueError("Eligible maximum omitted")
        detail["delta_abs_maxima"] = peak
        detail["delta_abs_day_error"] = (abs(detail["delivered_flow"]-detail["observed_flow"])
                                         -abs(detail["single_flow"]-detail["observed_flow"]))
        if name == "observed":
            np.testing.assert_allclose(detail["delta_abs_day_error"],old.delta_abs_observed_day_error_m3s,
                                       rtol=1e-8,atol=1e-9)
        for j,key in enumerate(FLUX):
            detail["single_"+key+"_mm"] = fluxes["single"][name][j]
            detail["delta_"+key+"_mm"] = fluxes["delivered"][name][j]-fluxes["single"][name][j]
        yield detail


def export(archive, prior, output):
    previous = pd.read_csv(FOLDER/"swat_summary.csv",dtype={"huc":str,"site":str})
    if len(previous) != 11 or previous.duplicated(["year","huc"]).any():
        raise ValueError("Changed diagnostic sample")
    results = []
    for row in previous.itertuples():
        results.extend(event_rows(archive,prior,row))
        print(row.year,row.huc,"verified",flush=True)
    output.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(results).to_csv(output,index=False,lineterminator="\n",float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","prior","output"):
        parser.add_argument(name,type=Path)
    export(**vars(parser.parse_args()))
