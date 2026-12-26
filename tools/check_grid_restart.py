"""Crash an isolated child, damage one saved slab and validate frozen NetCDF recovery."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import check_chunk_invariance as experiment


def worker(root, mode):
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph
    blocks = 0

    def stop_after_100(_message):
        nonlocal blocks
        blocks += 1
        # The executor reports once after slab 1 and then every hundred.
        if mode == "interrupt" and blocks == 2:
            if len(list((root / "cache").glob("*/*.slab"))) != 100:
                raise RuntimeError("Unexpected interruption boundary")
            os._exit(73)  # No Python exception unwinding, intentionally in this child only.

    size = 1 if mode == "control" else 4
    result = stream_frozen_graph(
        [root / "0.nc", root / "1.nc"], "pm",
        json.loads((root / "rule.json").read_text(encoding="utf8")), root / f"out{size}.nc",
        block_frames=size, model_constraints={"nonnegative": True}, progress=stop_after_100,
        checkpoint_dir=None if mode == "control" else root / "cache")
    summary = {k: result[k] for k in ("block_frames", "blocks", "assignment_counts", "input_file_bytes",
                                      "sha256_numeric", "values_read_back", "wall_seconds", "checkpoints")
               if k in result}
    (root / f"metrics{size}.json").write_text(json.dumps(summary), encoding="utf8")


def run(root, frames):
    from check_group_deployment import learn_grid_rule, _graph
    experiment.SHAPE = (frames, *experiment.SHAPE[1:])
    graph = dict(_graph(0, False), regime=learn_grid_rule()["frozen_tree"],
                 environment=dict(variable="PM10", unit="ug/m3"),
                 branches={"a": _graph(0, False), "blend": _graph(0, False, .75)})
    (root / "rule.json").write_text(json.dumps(graph), encoding="utf8")
    experiment.write_inputs(root)
    args = [sys.executable, "-B", __file__, "--worker", str(root), "--mode"]
    interrupted = subprocess.run([*args, "interrupt"], check=False)
    if interrupted.returncode != 73:
        raise RuntimeError(f"Expected controlled exit 73, got {interrupted.returncode}")
    if (root / "out4.nc").exists() or (root / "out4.receipt.json").exists():
        raise RuntimeError("Premature publication after crash")
    saved = list((root / "cache").glob("*/*.slab"))
    assert len(saved) == 100
    with next(p for p in saved if p.name == "4.slab").open("r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes([last ^ 1]))
    for mode in ("resume", "control"):
        subprocess.run([*args, mode], check=True)
    metrics = experiment.compare(root, 4)
    control = json.loads((root / "metrics1.json").read_text(encoding="utf8"))
    for field in ("sha256_numeric", "assignment_counts", "values_read_back"):
        assert metrics[field] == control[field]
    reuse = metrics["checkpoints"]
    assert (reuse["reused"], reuse["damaged"], reuse["recomputed"]) == (99, 1, metrics["blocks"] - 99)
    assert not list((root / "cache").glob("*/*.slab"))
    return dict(shape=experiment.SHAPE, interrupted_exit=73, partial_publication=False, slabs_saved=100,
                intentionally_damaged=1, recovered=metrics, control=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--mode", choices=("control", "interrupt", "resume"))
    parser.add_argument("--frames", type=int, default=501)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    if args.worker and args.mode:
        worker(args.worker, args.mode)
    elif args.output and args.frames > 400:
        with TemporaryDirectory() as work:
            result = run(Path(work), args.frames)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    else:
        parser.error("Pass --output FILE and --frames > 400")
