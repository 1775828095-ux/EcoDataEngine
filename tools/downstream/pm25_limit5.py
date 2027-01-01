"""Replay a training-only displacement cap through the unchanged PM2.5 acceptance path."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm4"
OUT = FOLDER.parent / "pm5"


def cap(frame):
    """Fit on 60 development days only. No future targets or approval flags are used."""
    if frame.attrs.get("pollutant") != "PM25" or len(frame) < 250:
        raise ValueError("Expected locked PM25 station panel")
    times = frame.grid_time
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("Invalid temporal ordering")
    first = frame.iloc[:60]
    noise = first.background.to_numpy() - first.observed.to_numpy()
    limit = .20 * float(np.sqrt(np.mean(noise**2)))
    x, y = frame.background.to_numpy(), frame.idw.to_numpy()
    if not np.isfinite(limit) or not np.isfinite([x, y]).all() or (np.minimum(x, y) < 0).any():
        raise ValueError("Invalid concentration")
    result = frame.copy()
    result["idw"] = x + np.clip(y - x, -limit, limit)
    return result, limit


def summary(frame):
    """Pair by original site indices and refuse any unapproved change to delivery."""
    ref = pd.read_csv(FOLDER/"reference.csv").query("mode == 'auto' and arm == 'combined'")
    keys = ["year", "site"]
    new = frame.set_index(keys).sort_index()
    old = ref.set_index(keys).sort_index()
    if not new.index.equals(old.index) or not old.index.is_unique:
        raise ValueError("Mismatched station or year")
    if (not np.allclose(new.base_rmse, old.base_rmse, rtol=1e-12, atol=1e-12)
            or not np.allclose(new.pilot, old.pilot)
            or (new.limit < 0).any() or not np.isfinite(new.limit).all()):
        raise ValueError("Changed baseline, panel or limit")
    rows = []
    for batch, mask in [("prior",new.index.get_level_values("year")>=2022),
                        ("extension",new.index.get_level_values("year")<2022)]:
        x, y = old[mask], new[mask]
        for tag, data, field in (("single",x,"base"), ("idw",x,"idw"),
                                 ("capped",y,"capped_input"), ("previous_candidate",x,"candidate"),
                                 ("new_candidate",y,"candidate"), ("previous_delivery",x,"default_rule"),
                                 ("new_delivery",y,"default_rule")):
            metric = data[field+"_rmse"]
            severe = data[field+"_severe"]
            if (not data[field+"_n"].eq(60).all() or not np.isfinite(metric).all()
                    or not severe.between(0,60).all() or (metric < 0).any()):
                raise ValueError("Invalid evaluation")
            if field == "default_rule":
                if data["product"].dtype != bool or (data.trial & data["product"]).any():
                    raise ValueError("Invalid decision")
                for k in ["rmse", "severe", "changed"]:
                    expected = np.where(data["product"],data["candidate_"+k],data["base_"+k])
                    if not np.allclose(expected, data[field+"_"+k],rtol=0,atol=1e-12):
                        raise ValueError("Delivery inconsistency")
            delta = metric - x.base_rmse
            rows.append(dict(batch=batch, method=tag, stations=len(data), days=60*len(data),
                             rmse=np.sqrt(np.mean(metric**2)), severe=int(severe.sum()),
                             better=int((delta < -1e-9).sum()), worse=int((delta > 1e-9).sum()),
                             tied=int((delta.abs() <= 1e-9).sum()),
                             delivered=str(data["product"].sum()) if field=="default_rule" else ""))
    return pd.DataFrame(rows)


def run(prior, extra, dest):
    from pm25_extension import YEARS, groups, evaluate_arm, digest
    dest.mkdir(exist_ok=False, parents=True)
    manifest = json.loads((FOLDER/"sources.json").read_bytes())["panel"]
    roster = pd.read_csv(FOLDER/"roster.csv", dtype={"aqs":str})
    rows = []
    for year, frames, info in groups(prior, extra, YEARS):
        if info != manifest[str(year)]:
            raise ValueError(f"Panel changed in {year}")
        for i, frame in enumerate(frames, 1):
            frozen = roster[(roster.year == year) & (roster.site == i)]
            if (list(frozen.aqs) != [f"{s:09d}" for s, _ in frame.attrs["sites"]] or
                    len(frame) != frozen.paired_days.iloc[0] or
                    str(frame.grid_time.iloc[-60].date()) != frozen.first_evaluation.iloc[0] or
                    str(frame.grid_time.iloc[-120].date()) != frozen.first_confirmation.iloc[0] or
                    str(frame.grid_time.iloc[59].date()) != frozen.last_fit.iloc[0]):
                raise ValueError("Station or isolation changed")
            # Same loader and all standard gates. 'idw' is the harness input slot.
            controlled, limit = cap(frame)
            _, (item,) = evaluate_arm([controlled], "auto", "combined")
            item["capped_input"] = item.pop("idw")
            rows.append(dict(year=year, site=i, limit=limit, **item))
        print(year, len(frames), flush=True)
        pd.json_normalize(rows, sep="_").to_csv(dest/"sites.csv",index=False,lineterminator="\n")
    if len(rows) != 95:
        raise ValueError("Incomplete replay")
    summary(pd.read_csv(dest/"sites.csv")).to_csv(dest/"summary.csv",index=False,lineterminator="\n")
    print("Locked plan", digest(OUT/"plan.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior","extra","dest"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
