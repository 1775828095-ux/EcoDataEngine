"""Bounded-memory deployment of explicitly time-separable registered DAGs.

Search and fitting happen before this boundary. This deliberately narrow adapter
does not certify temporal, spatial-neighbourhood or learned operations as separable.
"""
from pathlib import Path
from time import perf_counter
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


def predict_frozen(context, registry, graph, *, counts=None, extra=None):
    """Run the same pointwise decision on a selection panel or a full native slab."""
    variable = context.variable
    dims = context.sources[0].dataset[variable].dims
    def run(g):
        result, _ = Executor(context,registry).execute(g['records'],g['key'])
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
        indices = np.flatnonzero(valid)
        cache = {}
        def branch(key):
            if key not in cache:
                cache[key] = run(graph["branches"][key])
            return cache[key]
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
                        model_constraints=None, registry=None, progress=None):
    """Execute an aligned, frozen pointwise graph and verify every output slab.

    The input arrays remain on disk. Only a bounded time slab is materialised.
    Unknown operations fail closed; chunking must never change an algorithm.
    """
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError('Positive block_frames required')
    from ecodata.algorithms.platform_search import platform_registry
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
    if output.exists():
        raise ValueError('Output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    start = perf_counter()
    total = finite = blocks = 0
    digest = hashlib.sha256()
    try:
        inputs = [netCDF4.Dataset(str(p)) for p in paths]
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
        for ds in inputs:
            other = ds.variables[variable]
            if other.dimensions != dims or other.shape != shape:
                raise ValueError('Sources must already have equal dimensions and shapes')
            for d in dims:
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
                values = np.asarray(predict_frozen(context,registry,graph,counts=counts,extra=extra),dtype=dtype)
                if values.shape != (right-left,*shape[1:]) or not np.isfinite(values).all():
                    raise ValueError('Incomplete/nonfinite frozen deployment output')
                if (model_constraints or {}).get('nonnegative') and (values<0).any():
                    raise ValueError('Nonnegative output gate failed')
                target[left:right] = values
                dest.sync()
                back = _field(target, left, right)
                if not np.array_equal(values,back):
                    raise ValueError('Complete slab readback differs')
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
        output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
        return receipt
    finally:
        for ds in inputs:
            ds.close()
