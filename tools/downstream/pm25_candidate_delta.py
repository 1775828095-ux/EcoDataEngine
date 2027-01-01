"""Attribute changes in station-day losses, separately for trials and deliveries."""
import argparse
from pathlib import Path

import pandas as pd

from pm25_temporal_audit import EPS


def load(root, panel):
    data = pd.read_csv(root / panel / "daily.csv", dtype={"aqs": str})
    if data.duplicated(["aqs", "day"]).any() or not data.groupby("aqs").size().eq(60).all():
        raise ValueError("Expected unique 60-day evaluations")
    return data.sort_values(["aqs", "day"]).reset_index(drop=True)


def differences(before, after, transition):
    controls = ["year", "site", "aqs", "day", "observed", "background", "idw", "high", "allowance"]
    panels = {p.parent.name for p in after.glob("*/daily.csv")}
    if not panels or panels != {p.parent.name for p in before.glob("*/daily.csv")}:
        raise ValueError("Different panels")
    for panel in sorted(panels):
        a, b = load(before, panel), load(after, panel)
        pd.testing.assert_frame_equal(a[controls], b[controls], check_exact=True)
        base = (a.background - a.observed).abs()
        for product in ("candidate", "delivered"):
            old = (a[product] - a.observed).abs() - base
            new = (b[product] - b.observed).abs() - base
            added = (old <= EPS) & (new > EPS)
            exact = (base == 0) & added
            wrong = (b[product] - b.background) * (b.background - b.observed) > 0
            metrics = {
                "added": added, "avoided": (old > EPS) & (new <= EPS),
                "wins": (new < -EPS).astype(int) - (old < -EPS).astype(int),
                "exact_moved": exact, "wrong_direction": added & wrong,
                "overshoot": added & ~wrong & ~exact,
            }
            for key, indices in a.groupby("aqs").groups.items():
                idx = indices[a.loc[indices, product] != b.loc[indices, product]]
                if not len(idx):
                    continue
                row = dict(transition=transition, panel=panel, aqs=key, product=product,
                           changed=len(idx), delta_sse=float(((new + base)**2 - (old + base)**2).loc[idx].sum()))
                for label, frame in (("old", a), ("new", b)):
                    routes = frame.route if product == "candidate" else frame.route.where(
                        frame["product"], "original_background")
                    row[label + "_methods"] = "|".join(sorted(routes.loc[idx].unique()))
                for band, mask in (("high", a.high), ("ordinary", ~a.high)):
                    for label, values in metrics.items():
                        row[f"{band}_{label}"] = int(values.loc[idx][mask.loc[idx]].sum())
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--transition", required=True)
    args = parser.parse_args()
    rows = pd.DataFrame(differences(args.before, args.after, args.transition))
    rows.to_csv(args.output, mode="x", index=False, lineterminator="\n")
