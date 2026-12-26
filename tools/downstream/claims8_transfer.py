"""Offline, retrospective sensitivity of PM2.5 discovery to sample size and scheme."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup"
REFERENCE = HERE/"pm8/known"
KEY = ["year", "site", "aqs", "day"]
ARMS = ("balanced", "random")


def replay(arm, prior, extra, historical, work):
    from pm25_days7 import diagnostic
    from pm25_replay6 import panel, evaluate_arm
    from check_air_transfer import digest, paired_regimes, dr, go
    from ecodata.algorithms import pm25_local
    expected = json.loads((REFERENCE/"sources.json").read_bytes())
    rows, trace = [], []
    manifest = {m.__name__: digest(Path(m.__file__)) for m in (paired_regimes, dr, go, pm25_local)}
    for year, frames, info in panel(prior, extra, historical):
        if json.loads(json.dumps(info)) != expected[str(year)]:
            raise ValueError(f"Changed inputs {year}")
        for site, frame in enumerate(frames, 1):
            def collect(held, candidate, assignments, tree, delivered):
                rec = diagnostic(frame, year, site, held, candidate, assignments)
                rec["delivered"] = rec.candidate if delivered else rec.background
                rec["product"] = bool(delivered)
                trace.append(rec)
            _, (result,) = evaluate_arm([frame], "auto", arm, trace=collect)
            if result["pilot"] != 24 or result["candidate"]["severe"] != trace[-1].severe.sum():
                raise ValueError("Changed development size or score")
            rows.append(dict(year=year, site=site, pilot=result["pilot"],
                             verdict=result["verdict"], origin=result["origin"]))
        print(arm, year, len(rows), flush=True)
    pd.concat(trace).to_csv(work/(arm+".csv"), index=False, lineterminator="\n")
    pd.DataFrame(rows).to_csv(work/(arm+"_stations.csv"), index=False, lineterminator="\n")
    (work/(arm+"_source.json")).write_text(json.dumps(manifest, indent=2), encoding="utf8")


def grid_predict(a, b, registry):
    import xarray as xr
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.streaming_deployment import predict_frozen
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.desktop.sampled_grid import _graph
    sources = []
    for i, array in enumerate((a,b)):
        ds = xr.Dataset(dict(thickness=(("row","col"), array)), attrs=dict(source_id=f"source{i}"))
        ds.thickness.attrs.update(units="m", physical_variable="thickness",
                                  temporal_semantics="instantaneous", spatial_semantics="grid_estimate")
        sources.append(EcoDataBundle(ds))
    rule = dict(node_id="root", condition=dict(feature="spatial_gradient", op=">", threshold=5.0),
                left=dict(node_id="high", candidate_id="blend"), right=dict(node_id="low", candidate_id="a"))
    graph = dict(_graph(0, False), regime=rule, environment=dict(variable="thickness",unit="m"),
                 branches={"a":_graph(0, False),"blend":_graph(0, False, .75)})
    context = AlgorithmContext(sources=tuple(sources), variable="thickness",
                               semantic_type="continuous", model_constraints={})
    return predict_frozen(context, registry, graph)

def oracle(a, b):
    """Independent four-neighbour oracle, no calls to the implementation or router."""
    use = np.zeros(a.shape, dtype=bool)
    for x in (a,b):
        for axis in (0,1):
            v = x.swapaxes(0,axis).astype("f8")
            hit = np.abs(v[1:] - v[:-1]) > 5.
            flags = use.swapaxes(0,axis)
            flags[:-1] |= hit
            flags[1:] |= hit
    return np.where(use, .75*a.astype("f8")+.25*b, a).astype("f4"), use & np.isfinite(a)


def real_grid(work, folder, out):
    import hashlib
    import shutil
    import rasterio
    from rasterio.windows import Window
    from zipfile import ZipFile
    from ecodata.algorithms.platform_search import platform_registry
    from mf68_aquifers import FILES, checked_file
    name = "250m/thickness_shallow_aquifers_250"
    path = folder/(Path(name).name+".map.zip")
    digest = FILES[name][2]
    checked_file(path, None, digest, False)
    raw = work/"thickness.map"
    with ZipFile(path) as z, z.open(path.stem) as src, raw.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1<<20)
    registry = platform_registry()
    valid = blends = changed = disagree = 0
    max_abs = 0.
    result = work/"rows.f32"
    with rasterio.open(raw) as ds:
        def window(row, size):
            left = max(0, row-1)
            end = min(ds.height, row+size+1)
            field = ds.read(1, window=Window(0,left,ds.width,end-left), masked=True).filled(np.nan)
            return field, np.rint(field), slice(row-left,row-left+min(size,ds.height-row))
        with result.open("wb") as dst:
            for row in range(0, ds.height, 32):
                a,b,core = window(row, 32)
                v = grid_predict(a,b,registry) if np.isfinite(a).any() else a
                dst.write(np.asarray(v[core], dtype="<f4").tobytes())
                if row % 2048 == 0:
                    print("production", row, flush=True)
        hasher = hashlib.sha256()
        with result.open("rb") as src:
            for row in range(0, ds.height, 47):
                a,b,core = window(row, 47)
                prediction, flags = oracle(a,b)
                expected = prediction[core]
                data = src.read(expected.size*4)
                hasher.update(data)
                actual = np.frombuffer(data,dtype="<f4").reshape(expected.shape)
                ok = np.isfinite(expected)
                if not np.array_equal(np.isnan(expected),np.isnan(actual)) or np.isinf(actual).any():
                    raise ValueError("Incorrect mask")
                err = np.abs(expected[ok]-actual[ok])
                valid += int(ok.sum())
                changed += int(np.count_nonzero(actual[ok]!=a[core][ok]))
                blends += int(flags[core].sum())
                disagree += int(np.sum(err > 2*np.spacing(expected[ok])))
                max_abs = max(max_abs,float(err.max(initial=0.)))
            if src.read(1) or disagree:
                raise ValueError("Unexpected output")
        report = dict(archive=path.name,sha256=digest,rows=ds.height,cols=ds.width,count=ds.height*ds.width,
                      output_sha256=hasher.hexdigest(),bytes=result.stat().st_size,valid=valid,blend=blends,
                      changed=changed,max_abs=max_abs,beyond_2ulp=disagree,mask_mismatch=0,
                      production_rows=32,oracle_rows=47,halo=1)
    (out/"grid.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8",newline="\n")
    print(report)


def boundary_audit(work, out):
    """Counterfactual omission of halo rows, computed only on both sides of each seam."""
    import rasterio
    from rasterio.windows import Window
    stats = dict(edges=0, eligible=0, route_changes=0, value_changes=0)
    with rasterio.open(work/"thickness.map") as ds:
        for edge in range(32, ds.height, 32):
            top = edge - 2
            a = ds.read(1, window=Window(0, top, ds.width, min(4, ds.height-top)), masked=True).filled(np.nan)
            b = np.rint(a)
            ref, full = oracle(a, b)
            stats["edges"] += 1
            for part, ix, center in ((slice(0,2),-1,1), (slice(2,None),0,2)):
                broken, isolated = oracle(a[part], b[part])
                stats["eligible"] += int(np.sum(np.isfinite(ref[center])))
                stats["route_changes"] += int(np.sum(isolated[ix] != full[center]))
                stats["value_changes"] += int(np.sum(abs(ref[center]-broken[ix]) > 1e-6))
    (out/"seams.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8", newline="\n")
    print(stats)


def compare_days(ref, trial, arm):
    if ref.duplicated(KEY).any() or trial.duplicated(KEY).any():
        raise ValueError("Duplicate day")
    x = ref.set_index(KEY).sort_index()
    y = trial.set_index(KEY).sort_index()
    shared = ["observed", "background", "idw", "high", "allowance"]
    if not x[shared].equals(y[shared]):
        raise ValueError("Different validation panel")
    rows = []
    for key, g in x.groupby(level=["year","site","aqs"]):
        h = y.loc[g.index]
        if len(g) != 60 or h["product"].nunique() != 1:
            raise ValueError("Incomplete site")
        for item in (g,h):
            base = abs(item.observed-item.background)
            severe = abs(item.observed-item.candidate)-base > item.allowance
            if not severe.equals(item.severe):
                raise ValueError("Severity mismatch")
            expected = np.where(item["product"],item.candidate,item.background)
            np.testing.assert_array_equal(expected,item.delivered)
        shift = g.route != h.route
        changed = abs(g.candidate-h.candidate) > 1e-6
        def score(col):
            return float(np.sqrt(np.mean((g.observed-col)**2)))
        rows.append(dict(year=key[0],site=key[1],aqs=key[2],arm=arm,route=int(shift.sum()),
                         values=int(changed.sum()),high=int(g.high.sum()),high_values=int((g.high & changed).sum()),
                         high_bad=int((h.high & h.severe).sum()),other_bad=int((~h.high & h.severe).sum()),
                         introduced=int((~g.severe & h.severe).sum()),removed=int((g.severe & ~h.severe).sum()),
                         full=score(g.candidate),candidate=score(h.candidate),accepted=bool(h["product"].iloc[0]),
                         full_accepted=bool(g["product"].iloc[0]),delivered=score(h.delivered),
                         full_product=score(g.delivered),delivered_values=int((abs(g.delivered-h.delivered)>1e-6).sum())))
    return pd.DataFrame(rows)


def check_ablation(detail, path):
    table = pd.read_csv(path)
    for arm in ARMS:
        a = detail[detail.arm == arm].set_index(["year","site"]).sort_index()
        b = table[(table.arm == arm) & (table["mode"] == "auto")].set_index(["year","site"]).sort_index()
        if not a.index.equals(b.index) or not a.accepted.equals(b["product"]):
            raise ValueError("Incompatible arm")
        for col in ("candidate","delivered","high_bad","other_bad"):
            np.testing.assert_allclose(a[col], b[col], rtol=1e-10, atol=1e-10)


def summarize(work, out, ablation=None):
    def read(path):
        return pd.read_csv(path, dtype={"aqs":str})
    ref = read(REFERENCE/"after_daily.csv")
    results = pd.concat([compare_days(ref, read(work/(a+".csv")), a) for a in ARMS])
    modules = [json.loads((work/(arm+"_source.json")).read_bytes()) for arm in ARMS]
    if modules[0] != modules[1]:
        raise ValueError("Cannot compare different revisions")
    (out/"modules.json").write_text(json.dumps(modules[0], indent=2)+"\n", encoding="utf8",newline="\n")
    if ablation:
        check_ablation(results, ablation)
    if len(results) != 208 or ref.aqs.nunique() != 104:
        raise ValueError("Missing known stations")
    results.to_csv(out/"matched.csv", index=False, lineterminator="\n")
    for arm, r in results.groupby("arm"):
        print(arm, r[["route","values","high","high_values","high_bad","other_bad","introduced","removed",
                      "accepted","delivered_values"]].sum().to_dict(), int(r["values"].gt(0).sum()),
              int((r.accepted & r.full_accepted).sum()),
              np.sqrt((r[["candidate","delivered"]]**2).mean()).to_dict())
    plot(results, out/"sensitivity.svg")


def plot(results, path):
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="320" viewBox="0 0 880 320">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#1b3447" font-size="16">',
             '<text x="24" y="36" font-size="20" font-weight="bold">PM₂.₅ 开发抽样变化对 6,240 个站日的影响</text>',
             '<text x="24" y="68">与全部开发数据比较　　■ 24 日按块抽样　　● 24 日随机抽样</text>']
    for j, (label,col) in enumerate([("候选路线改变","route"),("候选数值改变","values"),("交付数值改变","delivered_values")]):
        y = 105 + 64*j
        chart.append(f'<text x="24" y="{y+10}">{label}</text>')
        for i, arm in enumerate(ARMS):
            n = int(results.loc[results.arm == arm,col].sum())
            width, yy, color = 570*n/6240, y+24*i, ("#167973","#ba593b")[i]
            symbol = ("■","●")[i]
            chart += [f'<text x="152" y="{yy+4}" fill="{color}">{symbol}</text>',
                      f'<rect x="182" y="{yy-10}" width="570" height="13" fill="#eff3f5"/>',
                      f'<rect x="182" y="{yy-10}" width="{width:.2f}" height="13" fill="{color}"/>',
                      f'<text x="769" y="{yy+4}">{n}</text>']
    chart.append('<text x="24" y="303" font-size="14">104 个已知站，每站最后 60 日。变化表示与全开发结果不同，不表示误差一定下降。</text></g></svg>')
    path.write_text("\n".join(chart)+"\n", encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--inputs", nargs=3, type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--grid",type=Path)
    parser.add_argument("--dest",type=Path)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--seams",action="store_true")
    parser.add_argument("--ablation",type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.summarize or args.grid or args.seams:
        if not args.dest:
            parser.error("Specify --dest")
        args.dest.mkdir(exist_ok=True, parents=True)
    if args.summarize:
        summarize(args.work,args.dest,args.ablation)
    if args.grid:
        real_grid(args.work, args.grid, args.dest)
    if args.seams:
        boundary_audit(args.work,args.dest)
    if args.arm:
        if not args.inputs:
            parser.error("Specify --inputs prior extra historical")
        replay(args.arm, *args.inputs, args.work)


if __name__ == "__main__":
    main()
