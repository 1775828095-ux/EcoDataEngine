"""Replay the seven fixed arms. Audit actual leaf use rather than a parent node's label."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .pm25_audit import HERE, load
else:
    from pm25_audit import HERE, load


def trace_site(future, candidate, assigned, tree, approved):
    base = future.background.to_numpy()
    observed = future.observed.to_numpy()
    err = np.abs(candidate - observed)
    prior = np.abs(base - observed)
    severe = err - prior > .2 * np.maximum(prior, np.sqrt(np.mean(prior**2)))
    if len(base) != 60 or len(assigned) != len(base) or not np.isfinite(err).all():
        raise ValueError("Unexpected future sample")
    rows = []
    for method in sorted(set(assigned)):
        keep = assigned == method
        if method == "original_background":
            np.testing.assert_array_equal(candidate[keep], base[keep])
        rows.append(dict(method=method, split=tree.get("condition") is not None, days=int(keep.sum()),
                         changed=int((np.abs(candidate[keep]-base[keep]) > 1e-6).sum()),
                         severe=int(severe[keep].sum()), released=approved,
                         candidate_sse=float(np.sum(err[keep]**2)), base_sse=float(np.sum(prior[keep]**2))))
    return rows


def verify(routes, ref):
    keys = list(ref.index.names)
    if routes.duplicated(keys + ["method"]).any() or routes.method.isna().any():
        raise ValueError("Invalid method identifiers")
    if (routes.days.le(0).any() or not routes.changed.between(0, routes.days).all()
            or not routes.severe.between(0, routes.days).all()
            or (routes.method.eq("original_background") & (routes.changed.ne(0) | routes.severe.ne(0))).any()):
        raise ValueError("Impossible route counts")
    group = routes.groupby(keys)
    totals = group[["days","changed","severe","candidate_sse","base_sse"]].sum()
    if (not totals.index.equals(ref.index) or not totals.days.eq(60).all()
            or not group.released.nunique().eq(1).all() or not group.split.nunique().eq(1).all()
            or not group.released.first().eq(ref["product"]).all()
            or not totals.changed.eq(ref.candidate_changed).all()
            or not totals.severe.eq(ref.candidate_severe).all()):
        raise ValueError("Changed station, days, score or delivery")
    for name in ("base", "candidate"):
        np.testing.assert_allclose(np.sqrt(totals[name+"_sse"]/totals.days), ref[name+"_rmse"],
                                   rtol=1e-10, atol=1e-10)


def run(data, dest):
    from check_pm25_transfer import panel, HASHES, PRIOR, PLANS, evaluate_arm

    ref = load(HERE/"post-root.csv")
    records = []
    pm10 = [data/f"daily_81102_{year}.zip" for year in PRIOR]
    pm25 = [data/f"daily_88101_{year}.zip" for year in HASHES]
    for year, frames, _ in panel(pm10, pm25):
        for mode, arm in PLANS:
            traces = []
            def trace(*args):
                traces.append(trace_site(*args))
            evaluate_arm(frames, mode, arm, trace=trace)
            if len(traces) != len(frames):
                raise ValueError("Missing site trace")
            for site, detail in enumerate(traces, 1):
                records.extend(dict(year=year, mode=mode, arm=arm, site=site, **row) for row in detail)
            print(year, mode, arm, len(records), flush=True)
    routes = pd.DataFrame.from_records(records)
    verify(routes, ref)
    routes.to_csv(dest, mode="x", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))
