"""One predeclared spatial review and low-level readback of 01 UTC master restarts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation, platform_registry
from ecodata.algorithms.spatial_fusion_task import blend_fields
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.blocked_confirmation import review
from ecodata.evaluation.quality_gates import ResultQualityGate

if __package__:
    from . import camx_aqs2016 as aqs, camx_restart_native as native, camx_restart_audit as audit
else:
    import camx_aqs2016 as aqs, camx_restart_native as native, camx_restart_audit as audit

PAIRS = "4eb1c93c186d8d9222e4debb41210c6252d6c13272fb372fdbbf4f35f73cc8eb"
EVAL = "205b0bccaaffc37cd2fc6b8b201e33e130cf66f5df9d3023ed5d30b61242ae8d"
SHARES = (.25, .5, .75, .9, .95)
OP = "fusion.primary_weighted_mean"
VAR = "ozone"
CELLS = ["row_0", "col_0"]


def split_name(row, col):
    key = f"camx-2016-06-10/36km/{row}/{col}".encode("ascii")
    code = int.from_bytes(hashlib.sha256(key).digest(), "big") % 5
    return ("held", "confirmation", "source", "source", "selection")[code]


def held_metadata(run):
    path = run / "predefined/evaluation/pairs.csv"
    if native.digest(path) != EVAL:
        raise ValueError("Changed master05 held stations")
    return pd.read_csv(path, usecols=["site", "datum", "latitude", "longitude", *CELLS])


def history(run, hourly):
    path = run / "aqs/pairs.csv"
    if native.digest(path) != PAIRS:
        raise ValueError("Changed master05 AQS pairs")
    data = pd.read_csv(path)
    data["group"] = [split_name(r, c) for r, c in zip(data.row_0, data.col_0)]
    if (data.site.duplicated().any() or
            set(data.loc[data.group == "held", "site"]) != set(held_metadata(run).site)):
        raise ValueError("Overlapping or displaced held stations")
    data = data.loc[data.group != "held"].copy()
    if (not pd.to_datetime(data.start_utc, utc=True).eq(aqs.START).all() or
            not pd.to_datetime(data.end_utc, utc=True).eq(aqs.START + aqs.HOUR).all() or
            not data.model_layer.eq(1).all() or not np.isfinite(data.observed_ppb).all() or
            not np.allclose(hourly[data.row_0, data.col_0], data.model_ppb, atol=1e-10, rtol=0)):
        raise ValueError("Mismatched preceding-hour observations or background")
    return {name: group for name, group in data.groupby("group")}


def increments(training, hourly):
    """Grid-cell means have equal weight at equal projected distances. No extrapolation."""
    if training.empty or any(split_name(r, c) != "source" for r, c in zip(training.row_0, training.col_0)):
        raise ValueError("Only the frozen source cells may supply increments")
    means = training.groupby(CELLS).observed_ppb.mean()
    num, den = np.zeros_like(hourly, dtype=float), np.zeros_like(hourly, dtype=float)
    y, x = np.ogrid[:hourly.shape[0], :hourly.shape[1]]
    for (row, col), val in means.items():
        distance2 = (y-row)**2 + (x-col)**2
        mask = (distance2 > 0) & (distance2 <= 9)
        num[mask] += (val - hourly[row, col]) / distance2[mask]
        den[mask] += 1. / distance2[mask]
    delta = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    for (row, col), val in means.items():
        delta[row, col] = val - hourly[row, col]
    delta[[0, -1], :] = 0.
    delta[:, [0, -1]] = 0.
    if not np.isfinite(delta).all() or not np.any(delta):
        raise ValueError("No valid historical contrast")
    return delta


def field(data, coords, dims, instant=False):
    return xr.DataArray(data, dims=dims, coords=coords, name=VAR, attrs=dict(
        units="ppb", physical_variable=VAR, spatial_semantics="grid_estimate",
        temporal_semantics="instantaneous" if instant else "hourly_mean", time_basis="UTC"))


def blend(bg, aux, weight):
    if weight not in SHARES or not bg.coords.to_dataset().identical(aux.coords.to_dataset()):
        raise ValueError("Unknown weight or incompatible inputs")
    sources = []
    for arr, origin in ((bg, "CAMx"), (aux, "CAMx_plus_previous_hour_residual")):
        ds = arr.to_dataset()
        ds.attrs.update(crs="EPSG:4326", source_id=origin, source_role="model_estimate")
        sources.append(ds)
    if weight == .5:
        out = sources[0].assign({VAR: bg.copy(data=blend_fields(bg.values, aux.values, .5))})
    else:
        context = AlgorithmContext(tuple(EcoDataBundle(ds) for ds in sources), VAR, "continuous",
                                   parameters=dict(primary_index=int(weight < .5),
                                                   primary_share=max(weight, 1-weight)))
        out = platform_registry().get(OP).run(context).data.dataset
    result = out[VAR].transpose(*bg.dims)
    quality = ResultQualityGate().validate(sources[0], out, variable=VAR, expected_output_unit="ppb")
    if (quality["status"] == "BLOCK" or not result.coords.to_dataset().equals(bg.coords.to_dataset())
            or not np.allclose(result, bg*weight + aux*(1-weight), rtol=0, atol=1e-5)):
        raise ValueError("Platform blend failed output checks")
    return result, quality["status"]


def station_fields(frame, bg, aux, split):
    coords = dict(site=frame.site.to_numpy(), lat=("site", frame.latitude.to_numpy()),
                  lon=("site", frame.longitude.to_numpy()))
    left, right, obs = [field(v, coords, ("site",)) for v in (
        bg[frame.row_0, frame.col_0], aux[frame.row_0, frame.col_0], frame.observed_ppb.to_numpy())]
    obs.attrs.update(spatial_semantics="point", split=split)
    return left, right, obs


def compact(score):
    return {key: score[key] for key in ("objective", "RMSE", "MAE", "Bias", "denominator",
                                             "evaluation_fingerprint")}


def choose(groups, bg, aux):
    a, b, labels = station_fields(groups["selection"], bg, aux, "search_validation")
    search = BlockedSearchValidation(labels, VAR, axes=["space"])
    controls = {k: search(v.to_dataset()) for k, v in (("original", a), ("full", b))}
    best = min(controls, key=lambda k: controls[k]["objective"])
    choices, quality = {}, {}
    for weight in SHARES:
        result, quality[str(weight)] = blend(a, b, weight)
        choices[weight] = search(result.to_dataset())
    chosen = min(choices, key=lambda k: choices[k]["objective"])
    a, b, labels = station_fields(groups["confirmation"], bg, aux, "independent_validation")
    check = BlockedReference(labels, VAR, axes=["space"])
    prediction, quality["confirmation"] = blend(a, b, chosen)
    confirmed = check(prediction.to_dataset())
    gates, comparison = {}, {}
    for key in dict.fromkeys(["original", best]):
        baseline = check((a if key == "original" else b).to_dataset())
        gates[key] = review(choices[chosen], controls[key], confirmed, baseline,
                            quality_pass=all(v == "PASS" for v in quality.values()))
        comparison[key] = compact(baseline)
    adopted = all(gate["recommended"] for gate in gates.values())
    return dict(weight=chosen, quality=quality, default="trial" if adopted else "original",
                controls={k: compact(s) for k, s in controls.items()},
                candidates={str(k): compact(s) for k, s in choices.items()},
                confirmation=compact(confirmed), confirmation_controls=comparison, gates=gates)


def layer_offset(stream):
    """Find only the first O3 layer; the pinned file is fully parsed before and after."""
    for size in (304, 60, 16):
        audit.record(stream, size)
    packed = audit.record(stream, 116*40)
    names = [packed[i:i+40:4].decode("ascii").strip() for i in range(0, len(packed), 40)]
    if names.count("O3") != 1 or audit.record(stream, 16) != audit.STAMP:
        raise ValueError("Missing restart species or timestamp")
    size = 44 + 91*158*4
    stream.seek(names.index("O3") * 20 * (size+8), 1)
    offset = stream.tell() + 4 + 44
    data = audit.record(stream, size)
    if data[4:44:4].decode("ascii").strip() != "O3":
        raise ValueError("Not the O3 payload")
    return offset


def save_arm(root, source, path, ppb, factor, original):
    if (ppb.shape != original.shape[1:] or not np.isfinite(ppb).all() or ppb.min() < 0 or
            not np.isfinite(factor).all() or factor.min() <= 0):
        raise ValueError("Invalid native O3 field")
    native_values = (ppb / factor).astype(">f4")
    changes = native_values != original[0]
    if changes[[0, -1], :].any() or changes[:, [0, -1]].any():
        raise ValueError("Changed outer ring")
    with source.open("rb") as stream:
        pos = layer_offset(stream)
    payload = native_values.tobytes()
    raw = source.read_bytes()
    with path.open("xb") as stream:
        stream.write(raw[:pos])
        stream.write(payload)
        stream.write(raw[pos+len(payload):])
    actual, mass, recovered, _ = native.native_state(root, path)
    got = path.read_bytes()
    end = pos + len(payload)
    if (raw[:pos] != got[:pos] or raw[end:] != got[end:] or not np.array_equal(actual[0], native_values)
            or not np.allclose(ppb, recovered, rtol=1e-7, atol=1e-7)):
        raise ValueError("Restart O3 change did not round trip")
    return dict(sha256=native.digest(path), cells_changed=int(changes.sum()), mass_mol=mass,
                readback_max_abs_ppb=float(np.abs(recovered - ppb).max()), o3_byte_offset=pos)


def prepare(root, work):
    run, receipt = native.source(root)
    initial = run / "outputs" / (native.PREFIX + "inst")
    average = run / "outputs" / (native.PREFIX + "avrg.grd01.nc")
    if (native.digest(average) != receipt["days"][0]["ozone"][0]["sha256"]
            or native.digest(initial) != audit.INSTANT):
        raise ValueError("Changed original O3 fields")
    original, mass, instant, factor = native.native_state(root, initial)
    if f"{mass:.4E}" != "2.9720E+11":
        raise ValueError("Incorrect first-hour final O3 budget")
    hourly = native.public.read_ozone(average, 10, 1, 1)[0, 0]
    groups = history(run, hourly)
    delta = increments(groups["source"], hourly)
    decision = choose(groups, hourly, np.maximum(0., hourly + delta))
    with xr.open_dataset(average, decode_times=False) as ds:
        dims = ("row", "col")
        coords = dict(lon=(dims, ds.longitude.values), lat=(dims, ds.latitude.values))
    left, right = [field(values, coords, dims, True) for values in (instant, np.maximum(0., instant+delta))]
    fields = dict(original=instant, full=right.values)
    for key, weight in (("fixed", .5), ("trial", decision["weight"])):
        candidate, status = blend(left, right, weight)
        decision["quality"][key] = status
        if status != "PASS":
            raise ValueError("Unconfirmed restart field quality")
        fields[key] = np.where(delta == 0, instant, candidate.values)
    fields["default"] = fields[decision["default"]]
    folder = work / "review"
    folder.mkdir(parents=True)
    arms, unique = {}, {}
    for arm in native.ARMS:
        entry = save_arm(root, initial, folder / (arm + ".inst"), fields[arm], factor, original)
        entry["solve_as"] = unique.setdefault(entry["sha256"], arm)
        arms[arm] = entry
    if arms["original"]["sha256"] != audit.INSTANT or len(unique) < 3:
        raise ValueError("Incorrect baseline or missing control contrast")
    for name, group in groups.items():
        group.to_csv(folder / (name + ".csv"), index=False)
    np.save(folder / "increment_ppb.npy", delta)
    decision.update(plan_sha256=native.PLAN_SHA, master05_sha256=native.RECEIPT_SHA,
                    groups={k: dict(sites=len(g), cells=len(g[CELLS].drop_duplicates()),
                                    sha256=native.digest(folder / (k + ".csv"))) for k, g in groups.items()},
                    history_sha256=PAIRS, held_metadata_sha256=EVAL, arms=arms,
                    hourly_below_zero_before_floor=int((hourly+delta < 0).sum()),
                    instantaneous_below_zero_before_floor=int((instant+delta < 0).sum()),
                    increment_sha256=native.digest(folder / "increment_ppb.npy"),
                    offline_native_replay=True, product_restart_supported=False)
    native.save(folder / "decision.json", decision)
    print(native.digest(folder / "decision.json"))
    print("Selected primary weight", decision["weight"], "default", decision["default"], unique)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    prepare(args.root, args.work)
