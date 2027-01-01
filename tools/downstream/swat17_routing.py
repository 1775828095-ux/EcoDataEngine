"""Audit routing against NAM's channel key and independent USGS downstream geometry."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from swat17_extend import OLD, expansion, rows, table
from swat17_pdds import records
from swat_native import digest


def gauge_bindings():
    old = {r["huc8"]: (r["channel"], r["comid"]) for r in rows(OLD / "cases.csv")}
    old.update({r["huc"]: (r["channel"], r["comid"]) for r in expansion()})
    return old


def network(z):
    reverse = defaultdict(set)
    listed = {}
    for kind, filename in (("sdc", "chandeg.con"), ("out", "outlet.con"), ("res", "reservoir.con")):
        for r in records(z, filename):
            source = (kind, r[0])
            if source in listed:
                raise ValueError("Duplicate model object")
            listed[source] = r
            for i in range(13, 13 + 4 * int(r[12]), 4):
                if float(r[i + 3]) > 0:
                    reverse[r[i], r[i + 1]].add(source)
    return reverse, listed


def ancestors(reverse, node):
    seen, todo = set(), [node]
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            todo.extend(reverse.get(current, ()))
    return seen


def geometry(data, source, target, gauge):
    """Use only a unique, continuous downstream-mainstem path to the same COMID."""
    features = data["features"]
    route = [str(f["properties"]["nhdplus_comid"]) for f in features]
    if (data["type"] != "FeatureCollection" or len(set(route)) != len(route)
            or route[:2] != [source, target]):
        raise ValueError("Unverified downstream edge")
    if gauge not in route:
        return None
    path = features[:route.index(gauge) + 1]
    points = [r["geometry"]["coordinates"] for r in path]
    if (any(r["geometry"]["type"] != "LineString" or len(c) < 2 for r, c in zip(path, points))
            or any(len(xy) != 2 or not all(math.isfinite(v) for v in xy)
                   or abs(xy[0]) > 180 or abs(xy[1]) > 90 for line in points for xy in line)
            or any(a[-1] != b[0] for a, b in zip(points, points[1:]))):
        raise ValueError("Discontinuous USGS downstream path")
    return len(path) - 1


def read_route(cache, source, target, gauge, fetch):
    path = cache / (source + ".json")
    if not path.exists() and fetch:
        if not source.isdecimal():
            raise ValueError("Invalid COMID")
        url = f"https://api.water.usgs.gov/nldi/linked-data/comid/{source}/navigation/DM/flowlines?distance=100&f=json"
        with urlopen(url, timeout=30) as f:
            body = f.read(6_000_001)
        if len(body) > 6_000_000:
            raise ValueError("Unexpected NLDI response size")
        geometry(json.loads(body), source, target, gauge)
        cache.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as output:
            output.write(body)
    return geometry(json.loads(path.read_bytes()), source, target, gauge), digest(path)


def closure(target, keys):
    """Can local plus all listed channel inflows explain cumulative area at printed precision?"""
    parts = [Decimal(target[8]), Decimal(target[7])]
    parts.extend(Decimal(r[8]) for r in keys if r[10] in {"lcha", "out"} and r[11] == target[2])
    delta = parts[0] - sum(parts[1:])
    tolerance = sum(Decimal(1).scaleb(p.as_tuple().exponent) / 2 for p in parts)
    return float(delta), abs(delta) <= tolerance


def inspect(path, station, cache, fetch=False):
    gauge, comid = station
    with ZipFile(path) as z:
        keys = records(z, "cha.key")
        reverse, model = network(z)
    channels = {r[0]: r for r in keys}
    by_comid = defaultdict(list)
    for item in keys:
        by_comid[item[2]].append(item[0])
    if (len(channels) != len(keys) or by_comid[comid] != [gauge]
            or set(channels) != {node[1] for node in model if node[0] == "sdc"}):
        raise ValueError("Incomplete or ambiguous reach mapping")
    forward = defaultdict(set)
    for child, parents in reverse.items():
        for parent in parents:
            forward[parent].add(child)
    upstream = ancestors(reverse, ("sdc", gauge))
    downstream = ancestors(forward, ("sdc", gauge))
    checked, issues = 0, []
    for r in keys:
        if r[0] == gauge or r[10] not in ("out", "lcha") or len(by_comid[r[11]]) != 1 or float(r[12]) <= 0:
            continue
        checked += 1
        src = ("sdc", r[0])
        dest = ("sdc", by_comid[r[11]][0])
        if (src in upstream) == (dest in upstream):
            continue
        info = model[src]
        distance, sha = read_route(cache, r[2], r[11], comid, fetch)
        delta, closed = closure(channels[dest[1]], keys)
        rejoins = any(n in model for n in downstream & ancestors(forward, src))
        can_test = (src not in upstream and dest in upstream and distance is not None and closed and rejoins
                    and r[10] == "lcha" and float(r[12]) == 1 and len(by_comid[r[2]]) == 1
                    and info[12:14] == ["1", "out"] and info[15:] == ["tot", "1"]
                    and dest not in ancestors(reverse, src) and float(channels[dest[1]][8]) > float(r[8]))
        issues.append(dict(huc=path.stem, gauge_channel=gauge, gauge_comid=comid, source=r[0],
                           source_comid=r[2], channel_in_key=dest[1], next_comid=r[11],
                           con_target=" ".join(info[13:]), con_upstream=src in upstream,
                           area_ratio=float(r[8]) / float(channels[gauge][8]), closure_ha=delta,
                           nldi_hops_to_gauge=distance, nldi_sha256=sha, diagnostic=can_test))
    return dict(huc=path.stem, gauge_channel=gauge, gauge_comid=comid, checked=checked,
                boundary_conflicts=len(issues), diagnostic_edges=sum(i["diagnostic"] for i in issues),
                archive_sha256=digest(path)), issues


def scan(basins, cache, out, fetch=False):
    coverage, rows_ = [], []
    for h, station in sorted(gauge_bindings().items()):
        data, conflicts = inspect(basins / (h + ".zip"), station, cache, fetch)
        coverage.append(data)
        rows_.extend(conflicts)
    table(out / "routing.csv", coverage)
    table(out / "edges.csv", rows_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("basins", "cache", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--fetch", action="store_true")
    scan(**vars(parser.parse_args()))
