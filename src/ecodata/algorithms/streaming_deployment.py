"""Bounded-memory deployment of explicitly time-separable registered DAGs.

Search and fitting happen before this boundary. This deliberately narrow adapter
does not certify temporal, spatial-neighbourhood or learned operations as separable.
"""
from pathlib import Path
from time import perf_counter
import os
from tempfile import TemporaryDirectory
import hashlib
import json

import netCDF4
import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.autonomous_decision import Executor
from ecodata.core.schemas import EcoDataBundle

TIME_SEPARABLE = frozenset({
    'fusion.primary_weighted_mean',
    'fusion.series_missing_fallback', 'constraint.series_nonnegative',
})


def _gradient_partition(tree, frames):
    """Evaluate a single spatial split without building unused per-pixel features."""
    import pandas as pd
    from .dynamic_regime_selection import evaluate_condition

    if (not tree.condition or tree.condition.feature != "spatial_gradient"
            or any(node is None or node.condition is not None for node in (tree.left, tree.right))
            or frames[0].ndim not in (2, 3) or frames[0].shape != frames[1].shape):
        return None
    # Each edge is shared by its two endpoints. Do not cross time boundaries.
    # A cell with either input missing will be masked out by the caller.
    gradient = np.zeros(frames[0].shape, dtype=float)
    for frame in frames:
        values = np.asarray(frame, dtype=float)
        for axis in (-1, -2):
            lines = np.swapaxes(values, axis, -1)
            dest = np.swapaxes(gradient, axis, -1)
            with np.errstate(invalid="ignore"):
                jump = np.abs(np.diff(lines, axis=-1))
            jump[~(np.isfinite(lines[..., :-1]) & np.isfinite(lines[..., 1:]))] = 0
            np.maximum(dest[..., :-1], jump, out=dest[..., :-1])
            np.maximum(dest[..., 1:], jump, out=dest[..., 1:])
    features = pd.DataFrame({"spatial_gradient": gradient.ravel()}, copy=False)
    return evaluate_condition(features, tree.condition)


def predict_frozen(context, registry, graph, *, counts=None, extra=None):
    """Run the same pointwise decision on a selection panel or a full native slab."""
    variable = context.variable
    dims = context.sources[0].dataset[variable].dims
    def run(g):
        executor = Executor(context, registry)
        executor.engine.single_use = True
        result, _ = executor.execute(g['records'], g['key'])
        return np.asarray(result[variable].transpose(*dims))
    if 'regime' not in graph:
        return run(graph)
    from .dynamic_regime_selection import RegimeNode, assign_tree_candidates, build_observable_pair_frame
    tree = RegimeNode(**graph['regime'])
    a,b = [s.dataset[variable].values.ravel() for s in context.sources]
    valid = np.isfinite(a) & np.isfinite(b)
    out = run(graph).copy()
    if counts is not None:
        counts["missing_input_fallback"] = counts.get("missing_input_fallback",0)+int((~valid).sum())
    recipes = graph.get("mixes",{})
    from .spatial_fusion_task import blend_fields
    if valid.any():
        # Bound feature-frame memory independently of the NetCDF slab size.
        cache = {key: out.copy() for key, spec in graph["branches"].items()
                 if spec["key"] == graph["key"] and spec["records"] == graph["records"]}
        def branch(key):
            if key not in cache:
                cache[key] = run(graph["branches"][key])
            return cache[key]
        if (not recipes and extra is None and graph.get("environment")
                and set(graph["environment"]) == {"variable", "unit"}):
            frames = [s.dataset[variable].values for s in context.sources]
            left = _gradient_partition(tree, frames)
            if left is not None:
                for node, selected in ((tree.left, left), (tree.right, ~left)):
                    use = valid & selected
                    n = int(np.count_nonzero(use))
                    if n:
                        key = node.candidate_id
                        np.copyto(out, branch(key), where=use.reshape(out.shape), casting="unsafe")
                        if counts is not None:
                            counts[key] = counts.get(key, 0) + n
                return out
        indices = np.flatnonzero(valid)
        for start in range(0,len(indices),65536):
            ix = indices[start:start+65536]
            features = extra(ix) if extra else {}
            if graph.get("environment"):
                from .environment_features import grid_signals
                frames = [s.dataset[variable].values for s in context.sources]
                features.update(grid_signals(*frames, ix, **graph["environment"]))
            assigned, _ = assign_tree_candidates(tree,build_observable_pair_frame(
                a[ix],b[ix],extra=features))
            for key in set(assigned):
                pos = ix[assigned==key]
                if counts is not None:
                    counts[key] = counts.get(key,0)+len(pos)
                if key in recipes:
                    spec = recipes[key]
                    x,y = spec["parents"]
                    out.flat[pos] = blend_fields(branch(x).flat[pos],branch(y).flat[pos],spec["weight"])
                else:
                    out.flat[pos] = branch(key).flat[pos]
    return out


def _validate(graph):
    records = graph['records']
    pending = [graph['key']]
    reachable = set()
    while pending:
        key = pending.pop()
        if key in reachable:
            continue
        reachable.add(key)
        row = records[key]
        if row['operation'] != 'source' and row['operation'] not in TIME_SEPARABLE:
            raise ValueError('Operation has no audited time-separability contract: '+row['operation'])
        pending.extend(row['parents'])


_STORAGE_ATTRS = frozenset({"_FillValue", "missing_value", "scale_factor", "add_offset", "_Unsigned"})


def _physical_attrs(var):
    # netCDF4 masks and unpacks before execution. Never reinterpret decoded
    # predictions using raw storage codes or bounds from a packed integer.
    skip = _STORAGE_ATTRS
    if any(key in var.ncattrs() for key in ("scale_factor", "add_offset", "_Unsigned")):
        skip = skip.union({"valid_min", "valid_max", "valid_range"})
    return {k: var.getncattr(k) for k in var.ncattrs() if k not in skip}


def _field(var, left, right):
    data = var[left:right]
    if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
        if not np.issubdtype(data.dtype, np.floating):
            data = data.astype(np.float64)
        return data.filled(np.nan)
    return np.asarray(data)


def stream_frozen_graph(paths, variable, graph, output, *, block_frames=4,
                        model_constraints=None, registry=None, progress=None,
                        checkpoint_dir=None, verify_before_publish=None):
    """Execute an aligned, frozen pointwise graph and verify every output slab.

    The input arrays remain on disk. Only a bounded time slab is materialised.
    Unknown operations fail closed; chunking must never change an algorithm.
    Pass a private checkpoint_dir to retain verified slabs across interruptions.
    Restart with the same arguments. Final output is always rebuilt and read back.
    A replay verifier may raise before either final path is published.
    """
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError('Positive block_frames required')
    from ecodata.algorithms.platform_search import platform_registry
    if checkpoint_dir is not None and registry is not None:
        raise ValueError("Checkpoints require the default platform registry")
    registry = registry or platform_registry()
    _validate(graph)
    for branch in graph.get('branches',{}).values():
        _validate(branch)
    for spec in graph.get('mixes',{}).values():
        if (spec.get("operation")!="spatial.blend" or len(spec["parents"])!=2
                or not set(spec["parents"])<=set(graph["branches"]) or not 0<spec["weight"]<1):
            raise ValueError("Invalid frozen group combination")
    counts = {}
    output = Path(output)
    evidence = output.with_suffix('.receipt.json')
    if output.exists() or evidence.exists():
        raise ValueError('Output or receipt already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = tuple(paths)
    cache = None
    if checkpoint_dir is not None:
        from .grid_checkpoints import VerifiedSlabs
        cache = VerifiedSlabs(checkpoint_dir, paths, variable, graph, block_frames, model_constraints)
    # A cancel or a failed readback must not leave a product at its final path.
    with TemporaryDirectory(dir=output.parent, prefix=".frozen-") as folder:
        staged = Path(folder) / "data.nc"
        receipt = _write_blocks(paths, variable, graph, staged, block_frames,
                                model_constraints, registry, progress, counts, cache)
        if cache is not None:
            receipt["checkpoints"] = cache.finish()
        receipt["output"] = str(output)
        receipt["variable"] = variable
        if verify_before_publish is not None:
            verify_before_publish(receipt)
        record = Path(folder) / "receipt.json"
        record.write_text(json.dumps(receipt, indent=2), encoding="utf8")
        # No overwrite, even if another process finishes the same target first.
        _publish(staged, output)
        try:
            _publish(record, evidence)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        if cache is not None:
            cache.discard()
        return receipt


def _publish(staged, target):
    if os.name == "nt":  # Windows rename fails if target already exists.
        staged.rename(target)
    else:
        os.link(staged, target)


def _axis_metadata(coord):
    units = str(getattr(coord, "units", "")).strip()
    calendar = str(getattr(coord, "calendar", "standard")).strip().lower()
    return units, "standard" if calendar == "gregorian" else calendar


def _write_blocks(paths, variable, graph, output, block_frames, model_constraints,
                  registry, progress, counts, cache=None):
    inputs = []
    start = perf_counter()
    total = finite = blocks = 0
    digest = hashlib.sha256()
    try:
        for path in paths:
            inputs.append(netCDF4.Dataset(str(path)))
        for ds in inputs:
            ds.set_auto_maskandscale(True)
        ref = inputs[0]
        arr = ref.variables[variable]
        # Packed data and integer sources can produce fractional values.
        # Keep simple unencoded floating-point deployments at their native precision.
        dtype = (arr.dtype if np.issubdtype(arr.dtype, np.floating)
                 and not any(k in arr.ncattrs() for k in ("scale_factor", "add_offset"))
                 else np.float64)
        dims, shape = arr.dimensions, arr.shape
        if not dims or dims[0] != 'time' or any(d not in ref.variables for d in dims):
            raise ValueError('Explicit leading time and named dimension coordinates required')
        if graph.get("regime") and graph.get("environment") and len(dims) != 3:
            raise ValueError("Environmental routing requires time and two spatial dimensions")
        for ds in inputs:
            other = ds.variables[variable]
            if other.dimensions != dims or other.shape != shape:
                raise ValueError('Sources must already have equal dimensions and shapes')
            for d in dims:
                if d not in ds.variables or ds.variables[d].dimensions != (d,):
                    raise ValueError("Missing or ambiguous coordinate " + d)
                if _axis_metadata(ref.variables[d]) != _axis_metadata(ds.variables[d]):
                    raise ValueError("Conflicting coordinate units or calendar for " + d)
                axis = ds.variables[d][:]
                if np.ma.is_masked(axis) or not np.array_equal(ref.variables[d][:], axis):
                    raise ValueError('Sources must already have identical coordinate arrays')
            for key in ('units','physical_variable','spatial_semantics','temporal_semantics'):
                if not hasattr(arr,key) or getattr(arr,key) != getattr(other,key,None):
                    raise ValueError('Unknown or conflicting '+key)
        with netCDF4.Dataset(str(output), 'w', format='NETCDF4') as dest:
            dest.setncatts({k:ref.getncattr(k) for k in ref.ncattrs()})
            for d, size in zip(dims,shape):
                dest.createDimension(d,size)
                coord = dest.createVariable(d, ref.variables[d].dtype, (d,))
                coord.setncatts({k:ref.variables[d].getncattr(k) for k in ref.variables[d].ncattrs() if k!='_FillValue'})
                coord[:] = ref.variables[d][:]
            target = dest.createVariable(variable, dtype, dims,
                chunksizes=(min(block_frames,shape[0]),*shape[1:]), fill_value=False)
            target.setncatts(_physical_attrs(arr))
            for left in range(0,shape[0],block_frames):
                right = min(left+block_frames,shape[0])
                restored = cache.load(left, (right-left, *shape[1:]), dtype) if cache is not None else None
                if restored is None:
                    block_counts = {}
                    bundles = []
                    for i, ds in enumerate(inputs):
                        coords = {d:ds.variables[d][left:right] if d=='time' else ds.variables[d][:] for d in dims}
                        field = ds.variables[variable]
                        data = xr.Dataset({variable:(dims, _field(field, left, right), _physical_attrs(field))},
                            coords=coords,
                            attrs={k:ds.getncattr(k) for k in ds.ncattrs()})
                        data.attrs.setdefault('source_id','source'+str(i))
                        bundles.append(EcoDataBundle(data))
                    context = AlgorithmContext(sources=tuple(bundles),variable=variable,
                        semantic_type='continuous',model_constraints=dict(model_constraints or {}))
                    extra = None
                    if graph.get("grid_features"):
                        if dims!=("time","lat","lon"):
                            raise ValueError("Calendar/position rules require named grid axes")
                        axis = ref.variables["time"]
                        dates = netCDF4.num2date(axis[left:right],axis.units,getattr(axis,"calendar","standard"))
                        months = np.array([stamp.month for stamp in dates])
                        hours = np.array([stamp.hour for stamp in dates])
                        def extra(pos):
                            t,y,x = np.unravel_index(pos,(right-left,*shape[1:]))
                            return dict(latitude=coords["lat"][y],longitude=coords["lon"][x],
                                        month=months[t],hour=hours[t])
                    values = np.asarray(predict_frozen(context,registry,graph,counts=block_counts,extra=extra),dtype=dtype)
                else:
                    values, block_counts = restored
                if values.shape != (right-left,*shape[1:]) or not np.isfinite(values).all():
                    raise ValueError('Incomplete/nonfinite frozen deployment output')
                if (model_constraints or {}).get('nonnegative') and (values<0).any():
                    raise ValueError('Nonnegative output gate failed')
                target[left:right] = values
                dest.sync()
                back = _field(target, left, right)
                if not np.array_equal(values,back):
                    raise ValueError('Complete slab readback differs')
                if cache is not None and restored is None:
                    cache.save(left, back, block_counts)
                for label, n in block_counts.items():
                    counts[label] = counts.get(label, 0) + n
                digest.update(back.tobytes())
                total += values.size
                finite += int(np.isfinite(back).sum())
                blocks += 1
                if progress and (blocks == 1 or right == shape[0] or blocks % 100 == 0):
                    progress(f"冻结方案已写入并回读 {right}/{shape[0]} 帧")
        receipt = dict(status='PASS',assignment_counts=counts,selection_performed=False,reference_used=False,
            audited_operations=sorted(TIME_SEPARABLE),graph=graph,shape=list(shape),
            block_frames=block_frames,blocks=blocks,values_written=total,
            values_read_back=total,finite_values=finite,sha256_numeric=digest.hexdigest(),
            wall_seconds=perf_counter()-start,input_file_bytes=sum(Path(p).stat().st_size for p in paths),
            output_file_bytes=output.stat().st_size,output=str(output))
        return receipt
    finally:
        for ds in inputs:
            ds.close()
