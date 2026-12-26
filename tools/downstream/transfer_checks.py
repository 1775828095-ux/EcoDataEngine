"""Cross-panel contrasts from the committed tables only. No selection from held data."""
import argparse
import csv
from collections import Counter
import io
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream"


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(data, *keys):
    result = {tuple(r[k] for k in keys): r for r in data}
    if len(result) != len(data):
        raise ValueError("Duplicate panel record")
    return result


def direction(value):
    if not math.isfinite(value):
        raise ValueError("Expected finite paired error")
    return "better" if value < 0 else "worse" if value > 0 else "tie"


def weather():
    old = index(rows("wrf/paired_trial_changes.csv"), "role", "cycle")
    new = index(rows("followup/new_metrics.csv"), "role", "case", "arm")
    if len(old) != 30 or set(new) != {(*k, a) for k in old for a in ("single","trial","fixed","platform")}:
        raise ValueError("Unmatched weather process")
    for (role, day), prior in sorted(old.items()):
        for metric in ("C", "m_s"):
            a = float(prior["delta_" + metric])
            score = "rmse_" + metric
            b = round(float(new[role, day, "trial"][score]) - float(new[role, day, "single"][score]), 5)
            if new[role, day, "platform"][score] != new[role, day, "single"][score]:
                raise ValueError("Unexpected default")
            yield dict(role=role, cycle=day, metric=metric, delta_sst_K=prior["delta_K"],
                       old_delta=a, new_delta=b, old_result=direction(a), new_result=direction(b),
                       new_stations=new[role, day, "single"]["paired"])


def flow():
    tables = [index(rows(f"swat/calendar/{year}/rain_vs_flow.csv"), "huc","site") for year in (2014,2019)]
    if not (len(tables[0]) == 26 and len(tables[1]) == 30 and tables[0].keys() <= tables[1].keys()):
        raise ValueError("Gauge or basin changed")
    for huc, site in sorted(tables[0]):
        entry = dict(huc=huc, site=site)
        for year, table in zip((2014,2019), tables):
            row = table[huc, site]
            entry.update({k+"_"+str(year):row[k] for k in
                ("upstream_changes","delta_upstream_proxy_rmse_mm","result","delta_rmse","delta_abs_peak")})
        yield entry


def air():
    panels = [index(rows("followup/" + v + "_sites.csv"), "year","site","mode","arm")
              for v in ("before","after")]
    if panels[0].keys() != panels[1].keys() or len(panels[1]) != 168:
        raise ValueError("Unpaired PM10 panel")
    for key in sorted(panels[1]):
        year, site, mode, arm = key
        if mode != "auto" or arm != "combined":
            continue
        a, b = (p[key] for p in panels)
        small, random, tree = (panels[1][year,site,m,k] for m,k in
                              (("auto","balanced"), ("auto","random"), ("tree","combined")))
        if len({(r["base_n"],r["base_rmse"]) for r in (a,b,small,random,tree)}) != 1:
            raise ValueError("PM10 baseline mismatch")
        out = dict(year=year, site=site, proposal_changed=int(a["origin"] != b["origin"]),
                   previous=a["origin"], current=b["origin"], verdict=b["verdict"],
                   local_actions=b["local_actions"], final_product=b["product"])
        for label,r in zip(("previous","current","balanced","random","tree"), (a,b,small,random,tree)):
            out[label+"_delta"] = float(r["candidate_rmse"]) - float(r["base_rmse"])
            out[label+"_severe"] = int(r["candidate_severe"])
            out[label+"_changed"] = int(r["candidate_changed"])
        yield out


def main(write):
    for name, fn in (("wrf",weather),("swat",flow),("air",air)):
        data = list(fn())
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        path = HERE / "followup" / (name + "_transfer.csv")
        if write:
            path.write_text(buf.getvalue(), encoding="utf8", newline="\n")
        elif path.read_text(encoding="utf8") != buf.getvalue():
            raise ValueError("Unreproducible table " + name)
        if name == "wrf":
            for metric in ("C","m_s"):
                p = [r for r in data if r["metric"] == metric and r["role"] == "new_weather_process"]
                print(metric, Counter((r["old_result"],r["new_result"]) for r in p))
        elif name == "swat":
            print(name, Counter((r["result_2014"], r["result_2019"]) for r in data))
        else:
            for label in ("previous","current","balanced","random","tree"):
                print(label, Counter(direction(r[label+"_delta"]) for r in data),
                      "severe", sum(r[label+"_severe"] for r in data))
            print("changed proposal",sum(r["proposal_changed"] for r in data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args().write)
