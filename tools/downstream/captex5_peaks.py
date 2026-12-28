"""Compare CAPTEX-1 peak sampling windows, never infer continuous plume arrival."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

CASES = ("grid", "blend", "reviewed")
START = datetime(1983, 9, 18, 17, tzinfo=timezone.utc)
END = datetime(1983, 9, 19, 6, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def load_windows(path):
    rows = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            start = datetime.fromisoformat(row["start_utc"].replace("Z", "+00:00"))
            hours = int(row["hours"])
            key = row["station"], start, hours
            values = float(row["measured_pg_m3"]), float(row["model_pg_m3"])
            if (not row["station"] or start.utcoffset() != timedelta(0)
                    or start.minute or start.second or start.microsecond or hours not in (3, 6)
                    or not START <= start < start + hours*HOUR <= END
                    or not all(math.isfinite(v) and v >= 0 for v in values)
                    or key in rows):
                raise ValueError(f"Invalid or repeated window: {key}")
            rows[key] = values
    if not rows:
        raise ValueError("No observations")
    return rows


def peak(windows, values):
    greatest = max(values)
    if greatest == 0:
        return "zero", None
    peaks = [w for w, value in zip(windows, values) if value == greatest]
    if len(peaks) > 1:
        return "tied", None
    return "unique", peaks[0]


def comparisons(data):
    baseline = data["grid"]
    groups = defaultdict(list)
    for name in CASES:
        if data[name].keys() != baseline.keys() or any(
                values[0] != baseline[key][0] for key, values in data[name].items()):
            raise ValueError("Inconsistent receptor windows or measured values")
    for station, start, duration in baseline:
        groups[station].append((start, duration))
    for station, windows in sorted(groups.items()):
        windows.sort()
        end = windows[-1][0] + HOUR*windows[-1][1]
        gaps = [(b-a)/HOUR-h for (a, h), (b, _) in zip(windows, windows[1:])]
        if any(g < 0 for g in gaps):
            raise ValueError("Overlapping observations")
        row = dict(station=station, complete_windows=len(windows), duration_h=windows[0][1],
                   hours_to_first=(windows[0][0]-START)/HOUR, internal_gap_h=sum(gaps),
                   hours_after_last=(END-end)/HOUR)
        eligible = len(windows) >= 2 and not any(gaps) and len({w[1] for w in windows}) == 1
        row["coverage"] = ("short" if len(windows) < 2 else "gap" if any(gaps)
                           else "constant_duration" if eligible else "mixed_duration")
        for name in ("observed", *CASES):
            values = [data["grid" if name == "observed" else name][station, w[0], w[1]][int(name != "observed")]
                      for w in windows]
            state, winner = peak(windows, values) if eligible else ("excluded", None)
            row[name+"_state"] = state
            row[name+"_start_utc"] = winner[0].isoformat().replace("+00:00", "Z") if winner else ""
            row[name+"_edge"] = ("first" if winner == windows[0] else "last"
                                 if winner == windows[-1] else "interior" if winner else "")
            if name == "observed":
                measured = winner
            else:
                # Compare window midpoints only if both sides have a unique, positive maximum.
                row[name+"_offset_h"] = ((winner[0]-measured[0])/HOUR if winner and measured else None)
        yield row


def main(folder):
    rows = list(comparisons({k: load_windows(folder/k/"paired.csv") for k in CASES}))
    joint = [r for r in rows if all(r[k+"_offset_h"] is not None for k in CASES)]
    summary = dict(coverage=Counter(r["coverage"] for r in rows),
                   states={k: Counter(r[k+"_state"] for r in rows) for k in ("observed", *CASES)},
                   common_stations=[r["station"] for r in joint],
                   unrestricted_interior_stations=[r["station"] for r in joint
                       if all(r[k+"_edge"] == "interior" for k in ("observed", *CASES))],
                   mean_window_offset_h={k: sum(r[k+"_offset_h"] for r in joint)/len(joint)
                                         if joint else None for k in CASES},
                   scope="13-hour truncated run; offset compares window centers only")
    with (folder/"peak_windows.csv").open("w", newline="", encoding="utf8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    (folder/"peak_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
