"""Replay the frozen station rainfall workflow on NAM HUC12 weather, excluding flow labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from swat_native import digest, rows
from swat_weather import BASINS, DATES, region_for


def support(mo, *, projects=None, dates=DATES):
    filters = None
    if projects is not None:
        # Conservative bounding rectangle for 60 km at the project latitudes.
        # Selection still uses the exact same distance function for each zone.
        points = []
        for path in projects.glob("*.pcp"):
            with path.open(encoding="latin1") as f:
                next(f)
                next(f)
                points.append(tuple(map(float, next(f).split()[2:4])))
        if not points or not np.isfinite(points).all():
            raise ValueError("Missing project weather coordinates")
        lat, lon = np.array(points).T
        if not ((np.abs(lat) <= 60).all() and (lon < -80).all() and (lon > -105).all()):
            raise ValueError("Unexpected NAM region")
        filters = [("latitude", ">=", lat.min()-0.6), ("latitude", "<=", lat.max()+0.6),
                   ("longitude", ">=", lon.min()-1.2), ("longitude", "<=", lon.max()+1.2)]
    records = pd.read_parquet(mo, filters=filters)
    records["date"] = pd.to_datetime(records.time_utc)
    panel = records.pivot(index="date", columns="station_id", values="precipitation").reindex(dates)
    # Development-period coverage only. Never filter on future completeness or discharge.
    valid = panel.loc[:str(dates[0].year+2)].notna().groupby(lambda d: d.year).sum().min() >= 240
    stations = records.loc[records.date < str(dates[0].year+3)].drop_duplicates("station_id").set_index("station_id")
    loc = stations.loc[valid[valid].index, ["latitude", "longitude"]].astype(float)
    return panel, loc


class InsufficientSupport(ValueError):
    """The background is valid, but available observations cannot support local fitting."""


def background(weather, dates=DATES):
    header = rows(weather)
    lat, lon = map(float, header[2][2:4])
    day = [int(r[0])*1000 + int(r[1]) for r in header[3:]]
    primary = pd.Series([float(r[2]) for r in header[3:]], index=day).reindex(dates.year*1000 + dates.day_of_year)
    if not np.isfinite(primary).all() or (primary < 0).any():
        raise ValueError("Project precipitation incomplete")
    return lat, lon, primary.to_numpy(float)


def local_inputs(weather, panel, loc, *, dates=DATES):
    lat, lon, bg = background(weather, dates)
    distance = 111.195*np.hypot(loc.latitude - lat, (loc.longitude-lon)*np.cos(np.radians(lat)))
    nearby = distance[distance <= 60].sort_values(kind="stable")
    if nearby.empty or nearby.iloc[0] > 30:
        raise InsufficientSupport("no_reference_within_30km")
    ref = nearby.index[0]
    others = loc.loc[nearby.index]
    sep = 111.195*np.hypot(others.latitude - loc.loc[ref].latitude,
                           (others.longitude-loc.loc[ref].longitude)*np.cos(np.radians(lat)))
    donors = nearby[sep > 1].iloc[:4]
    if len(donors) < 3:
        raise InsufficientSupport("fewer_than_3_distinct_donors_within_60km")
    vals = panel[donors.index].to_numpy(float)
    weights = np.where(np.isfinite(vals), 1/np.square(np.maximum(donors.to_numpy(), 1.)), 0.)
    available = (weights > 0).sum(axis=1) >= 2
    idw = np.divide((np.nan_to_num(vals)*weights).sum(axis=1), weights.sum(axis=1),
                    out=bg.copy(), where=available)
    reference = panel[ref].to_numpy(float).copy()
    reference[(dates.year >= dates[-1].year) | ~available] = np.nan
    frame = pd.DataFrame(dict(grid_time=dates, observed=reference, station=weather.stem,
                              latitude=lat, longitude=lon, background=bg, idw=idw))
    return frame, available, dict(reference=ref, reference_distance_km=float(nearby.iloc[0]),
                                  donors_km=donors.to_dict(), lat=lat, lon=lon)


def route(frame, available, folder, *, year=2019):
    from ecodata.desktop import paired_regimes as paired
    from ecodata.desktop.station_recommendation import RATIO
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
    from ecodata.algorithms.group_optimization import materialize

    # GHCN and NAM are compared by reported calendar day. Do not pass invented
    # interval bounds to algorithms that require a verified accumulation window.
    if frame.loc[frame.grid_time.dt.year >= year, "observed"].notna().any():
        raise ValueError("Evaluation labels in policy inputs")
    train = frame.loc[(frame.grid_time.dt.year == year - 4) & frame.observed.notna()]
    test = frame.loc[frame.grid_time.dt.year == year - 1]
    if len(train) < 60 or test.observed.count() < 60:
        raise InsufficientSupport("too_few_training_or_confirmation_days")
    variable = "precipitation"
    folder.mkdir(parents=True, exist_ok=False)
    for key, name in [("background","application_input.nc"), ("idw","idw.nc")]:
        arr = xr.DataArray(frame[key].to_numpy(), dims=["time"], coords={"time": frame.grid_time.to_numpy()},
                           attrs=dict(units="mm", physical_variable=variable, temporal_semantics="accumulation"))
        arr.to_dataset(name=variable).to_netcdf(folder/name, engine="h5netcdf")
    station = dict(station=frame.station.iloc[0],
                   paired_protocol=dict(train_times=list(train.grid_time), test_times=list(test.grid_time)),
                   candidate_product=folder/"idw.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="idw", quality=dict(status="PASS")))
    req = dict(variable=variable, unit="mm", nonnegative=True, temporal_semantics="accumulation",
               reference_basis="nearby_gauge_reported_date_proxy", recommendation_isolation=dict(status="RESERVED"),
               regime_candidates=[dict(correction=RATIO, proposed_groups=[], steps=["ratio"])],
               sampling_absolute_tolerance=dict(unit="mm", value=.05, evidence="GHCN PRCP 0.1 mm encoding"))
    report, product = paired.evaluate(frame, station, req, folder, api_key=None)
    (folder/"audit.json").write_text(json.dumps(report, default=str, ensure_ascii=False, indent=2),encoding="utf8")
    bg, other = frame.background.to_numpy(), frame.idw.to_numpy()
    pred = {"original_background":bg, "idw":other, RATIO:bg*correction_coefficients(train)[1]}
    clock = pd.DatetimeIndex(frame.grid_time)
    features = paired.observable_features(frame, clock, bg, variable, "mm")
    if report.get("rain_regime_state"):
        paired.extend_rain_predictions(report["rain_regime_state"], features, pred)
    recipes = report["group_optimization"]["recipes"]
    materialize(pred, recipes, recipes)
    tree = report.get("before_freeze_review", report["frozen_tree"])
    candidate, keys = apply_frozen_policy(tree, features, pred)
    uniform = pred[report["global_best_candidate"]]
    delivered = bg.copy()
    decision = report.get("delivery_review", {})
    if product:
        if not decision["recommended"] or report.get("trial_artifact"):
            raise ValueError("Unconfirmed default")
        with xr.open_dataset(product) as data:
            np.testing.assert_array_equal(data.time.values, clock.to_numpy())
            if data[variable].attrs["units"] != "mm":
                raise ValueError("Rainfall unit mismatch")
            delivered = data[variable].to_numpy().copy()
        check, _ = paired.apply_delivery_policy(report, features, pred, clock)
        np.testing.assert_array_equal(delivered, check)
    # A day with too few gauges is outside the local fusion domain for every arm.
    out = pd.DataFrame(dict(single=bg, fixed=(bg+other)/2, uniform=uniform,
                            candidate=candidate, delivered=delivered), index=clock).loc[str(year)].round(2)
    good = available[clock.year == year]
    out.loc[~good, :] = out.loc[~good, "single"].to_numpy()[:, None]
    if not np.isfinite(out.values).all() or (out.values < 0).any():
        raise ValueError("Invalid output")
    changed = (out != out["single"].to_numpy()[:,None]).sum().to_dict()
    return out, dict(accepted=bool(product), trial=bool(report.get("trial_artifact")),
                     verdict=report["verdict"], stage=decision.get("status"), changed=changed,
                     review=report.get("group_delivery_status"), proxy_confirmation_days=int(test.observed.count()),
                     proxy_train_days=len(train), supported_days=int(good.sum()),
                     uniform_key=report["global_best_candidate"],
                     candidate_keys=Counter(str(k) for k in keys[clock.year == year]))


def keep_unsupported(weather, folder, reason, *, dates=DATES):
    """Keep unsupported zone-days in every control. No fake validation or pseudo-observations."""
    lat, lon, bg = background(weather, dates)
    folder.mkdir(parents=True, exist_ok=False)
    data = pd.DataFrame({arm: bg for arm in ("single", "fixed", "uniform", "candidate", "delivered")},
                        index=dates).loc[str(dates[-1].year)]
    if not np.array_equal(data.single, data.single.round(2)):
        raise ValueError("Original precision cannot be preserved")
    report = dict(verdict="UNSUPPORTED", reason=str(reason), eligible_for_search=False)
    (folder/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return data, dict(reference=None, reference_distance_km=None, donors_km={}, lat=lat, lon=lon,
                      accepted=False, trial=False, verdict="UNSUPPORTED", stage=str(reason),
                      changed={key: 0 for key in data}, review=None, proxy_confirmation_days=None,
                      proxy_train_days=None, supported_days=0, uniform_key="original_background",
                      candidate_keys={})


def compute(work, huc, limit=None, *, expansion=False):
    where = work/"swat"/huc
    region = "expand" if expansion else region_for(huc)
    observations = work/(region+".parquet")
    weather_hash = digest(observations)
    # The expansion uses the verified 2016–19 single run with unmodified PCP files.
    projects = where/("single" if expansion else "original")
    panel, loc = support(observations, projects=projects if expansion else None)
    folder = where/"policy"
    folder.mkdir(exist_ok=True)
    results = {}
    for file in sorted(projects.glob("*.pcp"))[:limit]:
        code = file.stem
        private = folder/code
        record = folder/(code+".json")
        path = folder/(code+".csv")
        if record.exists():
            data = json.loads(record.read_text(encoding="utf8"))
            if (data["sha256"] != digest(path) or digest(file) != data["source_sha256"]
                    or data["program"] != digest(Path(__file__)) or data.get("gauge_sha256") != weather_hash):
                raise ValueError("Cached decision changed. Use fresh experiment directory")
        else:
            try:
                frame, available, info = local_inputs(file, panel, loc)
                output, detail = route(frame, available, private)
            except InsufficientSupport as reason:
                output, detail = keep_unsupported(file, private, reason)
                info = {}
            output.to_csv(path, index_label="date",float_format="%.2f")
            data = dict(**info, **detail, sha256=digest(path), source_sha256=digest(file),
                        program=digest(Path(__file__)), gauge_sha256=weather_hash)
            record.write_text(json.dumps(data,indent=2,default=str),encoding="utf8")
        print(code, data["verdict"], data["stage"], data["changed"],flush=True)
        results[code] = data
    if not limit:
        (folder/"decisions.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("huc", choices=BASINS)
    parser.add_argument("--limit", type=int)
    opts = parser.parse_args()
    compute(opts.work, opts.huc, opts.limit)
