"""Real CAMx point inventory stress test. No new pollution episode or fusion claim."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np

from ecodata.algorithms.streaming_deployment import stream_frozen_graph


def check_clock(dataset, expected_day):
    flags = dataset["TFLAG"][:]
    if (np.ma.is_masked(flags) or flags.shape[0] != 24 or not np.all(flags[:, :, 0] == expected_day)
            or not np.all(flags[:, :, 1] == np.arange(24)[:, None]*10000)):
        raise ValueError("Unexpected point inventory day or hourly order")


def run(source, output):
    graph = dict(key="bounded", records={
        "a": dict(operation="source", parents=[], parameters=dict(source="source0")),
        "bounded": dict(operation="constraint.series_nonnegative", parents=["a"], parameters={})})
    with source.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    rows = []
    with netCDF4.Dataset(source) as data:
        check_clock(data, 2016163)
        for name, field in data.variables.items():
            if not getattr(field, "var_desc", "").strip().endswith(" emissions"):
                continue
            if field.dimensions != ("TSTEP", "COL") or field.units.strip() not in {"mol hr-1", "g hr-1"}:
                raise ValueError("Unexpected emission structure")
            with TemporaryDirectory(dir=output.parent) as tmp:
                src, dst = Path(tmp)/"input.nc", Path(tmp)/"result.nc"
                with netCDF4.Dataset(src, "w") as converted:
                    for dim, size in zip(("time", "point"), field.shape):
                        converted.createDimension(dim, size)
                        axis = converted.createVariable(dim, "i4", (dim,))
                        axis[:] = np.arange(size)
                    converted["time"].units = "hours since 2016-06-11 00:00:00"
                    v = converted.createVariable(name, field.dtype, ("time", "point"))
                    v.setncatts(dict(units=field.units.strip(), physical_variable=name,
                                    temporal_semantics="mean", spatial_semantics="point"))
                    for start in range(0, 24, 4):
                        slab = field[start:start+4]
                        if np.ma.is_masked(slab) or not np.isfinite(slab).all():
                            raise ValueError("Incomplete inventory")
                        v[start:start+4] = slab
                result = stream_frozen_graph([src], name, graph, dst, block_frames=4,
                                             model_constraints={"nonnegative": True})
                negative = 0
                with netCDF4.Dataset(dst) as product:
                    for start in range(0, 24, 4):
                        raw = field[start:start+4]
                        negative += int((raw < 0).sum())
                        np.testing.assert_array_equal(product[name][start:start+4], np.maximum(raw, 0))
                rows.append(dict(field=name, unit=field.units.strip(), negatives=negative,
                                 **{k: result[k] for k in ("sha256_numeric", "blocks", "values_read_back")}))
                print(name, result["values_read_back"], flush=True)
    if not rows:
        raise ValueError("No eligible emission fields")
    report = dict(source=source.name, sha256=fingerprint, source_bytes=source.stat().st_size,
                  total_values=sum(row["values_read_back"] for row in rows), fields=rows)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
