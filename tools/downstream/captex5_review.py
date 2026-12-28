"""Run the unmodified platform review on a different weather station, without tracer labels."""
import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import xarray as xr

from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation
from ecodata.algorithms.spatial_fusion_task import blend_fields
from ecodata.evaluation.blocked_confirmation import review
from ecodata.evaluation.quality_gates import ResultQualityGate

if __package__:
    from . import captex5_native as native, captex5_compare as fixed
else:
    import captex5_native as native
    import captex5_compare as fixed

DAY = "https://www.ncei.noaa.gov/pub/data/noaa/1983/724290-93815-1983.gz"
DAY_HASH = "f8d2d6c82a621f21f217d4211bd4195d51e3f5a5c376afdab28c61730e995ee5"
TIMES = [native.START + n*native.arl.HOUR for n in range(native.HOURS+1)]


def independent(cache):
    path = cache / DAY.split("/")[-1]
    if not path.exists():
        import requests
        resp = requests.get(DAY, timeout=40)
        resp.raise_for_status()
        if native.arl.sha(gzip.decompress(resp.content)) != DAY_HASH:
            raise ValueError("Unexpected DAY station file")
        path.write_bytes(resp.content)
    data = gzip.decompress(path.read_bytes())
    if native.arl.sha(data) != DAY_HASH:
        raise ValueError("Station archive changed")
    rows = {}
    for line in data.decode("ascii").splitlines():
        dt = datetime.strptime(line[15:27], "%Y%m%d%H%M")
        if dt in TIMES:
            if dt in rows:
                raise ValueError("Duplicate DAY observation")
            rows[dt] = fixed.decode_record(line, day=True)
    return np.array([rows[t] for t in TIMES])


def grid_series(folder, cache):
    lon, lat, gamma = native.upper.grid()
    dist = np.hypot((lon+84.05)*np.cos(np.deg2rad(39.8)), lat-39.8)
    j = np.unravel_index(np.argmin(dist), dist.shape)
    c, s = np.cos(gamma[j]), np.sin(gamma[j])
    result = []
    for k in range(len(TIMES)):
        _, v = next(native.unpack(native.acquire(folder, cache, k+10)))
        u, w = v["U10M"][j], v["V10M"][j]
        result.append([u*c+w*s, w*c-u*s, v["T02M"][j]])
    return np.asarray(result)


def gate(key, unit, bg, aux, obs):
    def field(data):
        return xr.DataArray(data, name=key, dims=("time",), coords={"time": TIMES},
                            attrs={"units": unit, "spatial_semantics": "point"})

    candidate = blend_fields(bg, aux, .5)
    np.testing.assert_allclose(candidate, (bg+aux)/2, atol=1e-6, rtol=0)
    raw = field(bg).to_dataset()
    proposed = field(candidate).to_dataset()
    quality = ResultQualityGate().validate(raw, proposed, variable=key, expected_output_unit=unit)
    args = []
    for stage, typ, span in (("search_validation", BlockedSearchValidation, slice(0, 7)),
                             ("independent_validation", BlockedReference, slice(7, 14))):
        target = field(obs).isel(time=span)
        target.attrs.update(split=stage)
        scorer = typ(target, key, axes=["time"])
        args.extend([scorer(ds.isel(time=span)) for ds in (proposed, raw)])
    verdict = review(*args, quality_pass=quality["status"] == "PASS")
    return dict(unit=unit, quality=quality["status"], status=verdict["status"],
                recommended=verdict["recommended"], evidence=verdict["evidence_status"],
                version=verdict["version"], blocks=[x["objective"] for x in args])


def main(folder, cache, reference, output, evidence):
    raw, aux, obs = grid_series(folder, cache), fixed.observations(cache), independent(cache)
    variables = (("eastward_wind", "m/s"), ("northward_wind", "m/s"), ("air_temperature", "K"))
    gates = {key: gate(key, unit, raw[:, i], aux[:, i], obs[:, i])
             for i, (key, unit) in enumerate(variables)}
    # Wind is one vector. Keep both original components if either misses its gate.
    wind = gates["eastward_wind"]["recommended"] and gates["northward_wind"]["recommended"]
    temp = gates["air_temperature"]["recommended"]
    fields = np.asarray([wind, wind, temp])
    choices = {"grid": raw, "blend": (raw+aux)/2}
    selected = "blend" if wind and temp else "grid"
    if wind != temp:
        selected = "reviewed"
        applied = np.where(fields, aux, raw)
        choices[selected] = (raw + applied)/2
        native.run(folder, cache, reference, output/selected, evidence/selected,
                   applied, "wind_blended" if wind else "temperature_blended")
    for name, columns in choices.items():
        met = (evidence/name/"ISCMET.txt").read_text(encoding="ascii").splitlines()[1:]
        if len(met) != native.HOURS:
            raise ValueError("Missing solver forcing")
        for t, a, b, row in zip(TIMES, columns, columns[1:], met):
            # PBL and solar are unchanged; verify exact wind and temperature in existing solver runs.
            if native.isc_line(t, *((a+b)/2), 1000, 0)[:32] != row[:32]:
                raise ValueError("Candidate did not drive the archived run")
    result = json.loads((evidence/selected/"run.json").read_text(encoding="utf8"))
    summary = dict(validation_site=DAY, source_site=fixed.NOAA,
                   split_utc=TIMES[7].isoformat()+"Z", selection_count=7, confirmation_count=7,
                   blocks_order="selection blend, selection grid, confirmation blend, confirmation grid",
                   gates=gates, delivered=selected, wind_blend=wind, temperature_blend=temp,
                   reused_solver=wind == temp, output_sha256=result["sha256"]["CPUF.CON"],
                   new_solver_runs=int(wind != temp))
    (evidence/"review.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "reference", "output", "evidence"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
