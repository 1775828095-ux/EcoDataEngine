"""A station-only, one-hour residual persistence check, not a transport-model run."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import air5_compare as a
    from . import air6_download as dl
else:
    import air5_compare as a
    import air6_download as dl


def pairs(cache, extra):
    names = dl.registry(cache)
    log = a.tx.load(cache/"tx", a.tx.RUNS)
    for month, start in a.ref.STARTS.items():
        data = dl.development(cache, month).copy()
        data["end_utc"] = pd.to_datetime(data.end_utc, utc=True)
        cmaq, meta = a.read_cmaq(extra, month)
        if month in a.tx.DATES:
            obs = a.tx.load(cache/"tx", a.tx.obs_path(month))
            paths = a.tx.urls(log, month, names)
        for row in data.itertuples():
            code = "48"+row.site[3:].replace("-","")
            if code in a.targets() or row.end_utc != start+a.HOUR:
                raise ValueError("Target contamination or unexpected sampling interval")
            for model in a.MODELS if month in a.tx.DATES else a.MODELS[:1]:
                item = dict(window=month, model=model, site=row.site, role=row.role,
                            longitude=row.longitude, latitude=row.latitude, start_utc=start, end_utc=row.end_utc)
                if model == a.MODELS[0]:
                    sim, proof = cmaq[cmaq.SiteId.eq(code)], meta
                else:
                    if code not in names or code not in obs["sites"]:
                        yield dict(item, status="no_unique_cams_match")
                        continue
                    sim, proof = a.read_camx(extra, month, code, names, obs, paths[code])
                item.update(url=proof["url"], sha256=proof["sha256"])
                sample = sim.loc[sim.utc.eq(start)]
                if len(sample) != 1:
                    yield dict(item, status="missing_or_ambiguous")
                    continue
                s = sample.iloc[0]
                dist, same = a.position(s.Longitude, s.Latitude, row.longitude, row.latitude, model)
                if model == a.MODELS[0]:
                    j, k = a.footprint(*a.grid(s.Longitude, s.Latitude, model), model)
                    if s.Column != j+1 or s.Row != k+1:
                        raise ValueError("CMAQ footprint mismatch")
                if not same:
                    yield dict(item, status="different_footprint")
                elif not np.isfinite([s.O3_ob, s.O3_mod, row.o3_ppb]).all() or min(s.O3_mod, row.o3_ppb) < 0:
                    yield dict(item, status="missing_or_negative")
                elif abs((s.O3_ob if model == a.MODELS[0] else np.trunc(s.O3_ob))-row.o3_ppb) > 1e-6:
                    yield dict(item, status="value_mismatch")
                else:
                    yield dict(item, status="paired", observed=row.o3_ppb, modeled=s.O3_mod)


def correction(dev, target, start, lon, lat):
    if (dev.site.duplicated().any() or dev.site.eq(target).any() or not dev.role.eq("development").all()
            or not dev.start_utc.eq(start).all() or not dev.end_utc.eq(start+a.HOUR).all()):
        raise ValueError("Invalid station role, time or duplicate donor")
    if not (np.isfinite([lon, lat]).all() and np.isfinite(
            dev[["latitude", "longitude", "observed", "modeled"]].to_numpy(dtype=float)).all()):
        raise ValueError("Incomplete station coordinates or measurements")
    p, q = np.radians(lat), np.radians(dev.latitude)
    angle = (np.sin((q-p)*.5)**2 + np.cos(q)*np.cos(p)*np.sin(np.radians(dev.longitude-lon)*.5)**2)
    km = 12742*np.arcsin(np.sqrt(np.clip(angle,0,1)))
    nearest = dev.assign(km=km).loc[km.gt(0)&km.le(150)].sort_values(["km","site"]).head(3)
    if len(nearest) != 3:
        return 0., ""
    return float(np.average(nearest.observed-nearest.modeled, weights=nearest.km**-2)), "|".join(nearest.site)


def replay(dev, holdout, coords):
    usable = dev[dev.status.eq("paired")]
    if set(usable.site) & set(holdout.site):
        raise ValueError("Station reused for evaluation")
    results = []
    for (month,model,site), group in holdout.groupby(["window","model","site"]):
        start = a.ref.STARTS[month]
        loc = coords.loc[(month, site)]
        donors = usable[usable.window.eq(month) & usable.model.eq(model)]
        delta, codes = correction(donors, site, start, loc.longitude, loc.latitude)
        group = group.sort_values("utc")
        if not pd.DatetimeIndex(group.utc).equals(pd.date_range(start,periods=24,freq="h")):
            raise ValueError("Incomplete or shifted independent day")
        values = group.iloc[1:].copy()
        values["correction_ppb"] = delta
        values["donors"] = codes
        values["estimate_ppb"] = (values.modeled_ppb+delta).clip(lower=0)
        results.append(values)
    return pd.concat(results,ignore_index=True)


def metrics(rows):
    result = []
    for (model,year), data in rows.groupby(["model",rows.window.str[:4]]):
        for scope, group in (("full",data),("supported",data[data.donors.fillna("").ne("")])):
            if not len(group):
                continue
            out = dict(model=model, year=year, scope=scope, hours=len(group), station_days=len(group)//23)
            for key, column in (("raw","modeled_ppb"),("shift","estimate_ppb")):
                error = group[column] - group.observed_ppb
                out[key+"_rmse"] = float(np.sqrt(np.mean(error**2)))
                out[key+"_mae"] = float(np.mean(abs(error)))
            result.append(out)
    return pd.DataFrame(result)


def run(cache, extra, dest):
    dev = pd.DataFrame(pairs(cache, extra))
    holdout = pd.read_csv(a.HERE/"paired.csv", dtype={"window":str}, parse_dates=["utc"])
    coords = pd.concat([a.observation_panel(cache,str(y)) for y in (2018,2019)])
    coords = coords[coords.role.eq("holdout")].copy()
    coords["window"] = coords.start_utc.dt.strftime("%Y%m")
    coords = coords[["window","site","longitude","latitude"]].drop_duplicates()
    coords = coords.set_index(["window","site"])
    if not coords.index.is_unique or not set(coords.index.get_level_values("site")).isdisjoint(dev.site):
        raise ValueError("Ambiguous target position or leaked target")
    rows = replay(dev, holdout, coords)
    summary = metrics(rows)
    dest.mkdir(exist_ok=True,parents=True)
    for name, frame in (("targets", coords.reset_index()), ("donors",dev),("evaluation",rows),("summary",summary)):
        frame.to_csv(dest/(name+".csv"),index=False,lineterminator="\n")
    print(dev.status.value_counts(), summary.round(4).to_string(index=False), sep="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","extra","dest"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
