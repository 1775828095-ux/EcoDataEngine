"""Check a learned PM10 split across NetCDF slab lengths on moving, incomplete fields."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
import psutil

SHAPE = (37, 257, 257)
BLOCKS = (1, 4, 13)


def fields(t):
    y, x = np.indices(SHAPE[1:])
    # Shift plumes and switch the level between adjacent frames. Spatial
    # gradients should never compare the last row with the next frame.
    a = 30. + x + y + 80*(t % 2) + 50*((x + 7*t) % 43 == 0)
    b = a + 8.
    hole = (x + y*3 + 29*t) % 101
    a[hole == 0] = np.nan
    b[hole == 1] = np.nan
    return a, b


def write_inputs(root):
    for j in (0, 1):
        with nc.Dataset(root/f"{j}.nc", "w") as ds:
            dims = ("time", "lat", "lon")
            for key, n in zip(dims, SHAPE):
                ds.createDimension(key, n)
                coord = ds.createVariable(key, "f8", (key,))
                coord[:] = np.arange(n) if key == "time" else np.arange(n)/10.
            ds["time"].units = "hours since 2020-01-01 00:00:00"
            v = ds.createVariable("pm", "f8", dims, fill_value=np.nan)
            v.setncatts(dict(physical_variable="PM10", units="ug/m3",
                            spatial_semantics="grid_estimate", temporal_semantics="instantaneous"))
            for t in range(SHAPE[0]):
                v[t] = fields(t)[j]


def oracle(t):
    # Independently mark both ends of finite high-contrast edges within
    # one frame. Missing centers take the other source without weighting.
    a, b = fields(t)
    high = np.zeros_like(a, dtype=bool)
    for source in (a, b):
        for axis in (0, 1):
            jumps = np.abs(np.diff(source, axis=axis)) > 20
            high.swapaxes(0, axis)[:-1] |= jumps.swapaxes(0, axis)
            high.swapaxes(0, axis)[1:] |= jumps.swapaxes(0, axis)
    missing_a, missing_b = ~np.isfinite(a), ~np.isfinite(b)
    assert not np.any(missing_a & missing_b)
    use = high & ~missing_a & ~missing_b
    return np.where(missing_a, b, a) + 2.*use, use, missing_a, missing_b


def deploy(root, size):
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph
    graph = json.loads((root/"rule.json").read_text(encoding="utf8"))
    path = root/f"out{size}.nc"
    r = stream_frozen_graph([root/"0.nc", root/"1.nc"], "pm", graph, path,
                            block_frames=size, model_constraints={"nonnegative": True})
    m = psutil.Process().memory_info()
    result = {key: r[key] for key in ("blocks", "block_frames", "wall_seconds",
              "values_read_back", "sha256_numeric", "input_file_bytes", "assignment_counts")}
    result["peak_working_set_bytes"] = getattr(m, "peak_wset", None)
    (root/f"metrics{size}.json").write_text(json.dumps(result), encoding="utf8")


def compare(root, size):
    result = json.loads((root/f"metrics{size}.json").read_text(encoding="utf8"))
    max_error = 0.
    weighted = gap_a = gap_b = 0
    with nc.Dataset(root/f"out{size}.nc") as ds, nc.Dataset(root/"out1.nc") as reference:
        ds.set_auto_mask(False)
        reference.set_auto_mask(False)
        assert ds["pm"].shape == SHAPE
        for t in range(SHAPE[0]):
            output = ds["pm"][t]
            np.testing.assert_array_equal(output, reference["pm"][t])
            expected, use, ma, mb = oracle(t)
            np.testing.assert_array_equal(output[ma | mb], expected[ma | mb])
            valid = ~(ma | mb)
            np.testing.assert_array_equal(output[valid] != fields(t)[0][valid], use[valid])
            delta = np.abs(output - expected)
            if not np.all(delta <= 2*np.spacing(expected)):
                raise AssertionError(f"Independent formula failed at frame {t}")
            max_error = max(max_error, float(delta.max()))
            weighted += int(use.sum())
            gap_a += int(ma.sum())
            gap_b += int(mb.sum())
    total = int(np.prod(SHAPE))
    assert result["values_read_back"] == total
    assert result["assignment_counts"] == dict(blend=weighted, a=total-weighted-gap_a-gap_b,
                                               missing_input_fallback=gap_a+gap_b)
    return dict(result, max_absolute_error=max_error, missing_primary=gap_a, missing_support=gap_b)


def run(root):
    from check_group_deployment import learn_grid_rule, _graph
    report = learn_grid_rule()
    graph = dict(_graph(0, False), regime=report["frozen_tree"],
                 environment=dict(variable="PM10", unit="ug/m3"),
                 branches={"a": _graph(0, False), "blend": _graph(0, False, .75)})
    (root/"rule.json").write_text(json.dumps(graph), encoding="utf8")
    write_inputs(root)
    results = []
    for size in BLOCKS:
        # A fresh worker per setting keeps the process working-set high water marks distinct.
        subprocess.run([sys.executable, "-B", __file__, "--worker", str(root),
                        "--size", str(size)], check=True)
        results.append(compare(root, size))
        print(size, results[-1], flush=True)
    assert len({r["sha256_numeric"] for r in results}) == 1
    return dict(shape=SHAPE, origin=report["rule_origin"], tree=report["frozen_tree"],
                decision=report["verdict"], runs=results, exact_across_sizes=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, default=SHAPE[0])
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, choices=BLOCKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("Expected a positive number of frames")
    SHAPE = (args.frames, *SHAPE[1:])
    if args.worker and args.size:
        deploy(args.worker, args.size)
    elif args.output:
        with TemporaryDirectory() as folder:
            report = run(Path(folder))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                               encoding="utf8", newline="\n")
    else:
        parser.error("Pass --output FILE")
