"""Bounded-memory deployment of explicitly time-separable registered DAGs.

Search and fitting happen before this boundary. Frame filters keep complete spatial support.
Only audited local operations can also split a frame into overlapping row strips.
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

# These registered kernels estimate noise, intensity ranges or coefficients
# independently per frame. None may be run on cropped strips.
FULL_FRAME = frozenset({
    "fusion.wavelet_detail_transfer", "fusion.guided_filter",
    "spatial.wavelet_lowpass", "spatial.denoise_tv", "spatial.denoise_bilateral",
})
MEDIAN = "spatial.median_filter"
TIME_SEPARABLE = FULL_FRAME | frozenset({
    MEDIAN,
    'fusion.primary_weighted_mean',
    'fusion.series_missing_fallback', 'constraint.series_nonnegative',
})


def _operations(graph):
    return [node["operation"] for node in graph["records"].values()]


def _layout(graph):
    groups = [_operations(g) for g in (graph,*graph.get("branches",{}).values())]
    return any(FULL_FRAME.intersection(ops) for ops in groups),max(ops.count(MEDIAN) for ops in groups)


def frozen_branches(tree, candidates, mixes):
    """Only deployed leaves may contribute an IO requirement or a memory cost."""
    def leaves(node):
        if not node.get("condition"):
            return {node["candidate_id"]}
        return leaves(node["left"]) | leaves(node["right"])
    keys = leaves(tree)
    blends = {key:mixes[key] for key in sorted(keys) if key in mixes}
    needed = keys - blends.keys()
    for spec in blends.values():
        needed.update(spec["parents"])
    return {k:candidates[k] for k in sorted(needed)},blends


def _strips(height, rows, depth):
    """Keep a one-row halo per 3x3 operation. Only write the non-overlap."""
    for start in range(0,height,rows):
        end = min(start+rows,height)
        begin,stop = max(0,start-depth),min(height,end+depth)
        if depth and stop-begin<3:
            begin = max(0,stop-3)
        yield slice(begin,stop),slice(start-begin,end-begin),slice(start,end)


def predict_frozen(context, registry, graph, *, counts=None, extra=None, core=None, reverse_axes=()):
    """Run the same pointwise decision on a selection panel or a full native slab."""
    variable = context.variable
    dims = context.sources[0].dataset[variable].dims
    def run(g):
        ops = _operations(g)
        if MEDIAN in ops or FULL_FRAME.intersection(ops):
            if dims != ("time","lat","lon"):
                raise ValueError("Frame operations require a labelled time/lat/lon raster")
            from dataclasses import replace
            for bundle in context.sources:
                field = bundle.dataset[variable]
                if (field.attrs.get("temporal_semantics")!="instantaneous" or
                        field.attrs.get("spatial_semantics") not in {"grid_estimate","point"}):
                    raise ValueError("No verified areal or interval support for this frame operation")
            frames = []
            for t in range(context.sources[0].dataset.sizes["time"]):
                # Keep the timestamp as a scalar. Do not let a plugin infer
                # the time window or mix neighbouring dates.
                # The raster reader uses north-to-south, west-to-east order.
                # Preserve that order for direction-sensitive kernels, then
                # restore the native order before routing or trimming the halo.
                flip = {axis:slice(None,None,-1) for axis in reverse_axes}
                sources = tuple(EcoDataBundle(b.dataset.isel(time=t,**flip)) for b in context.sources)
                result,_ = Executor(replace(context,sources=sources),registry).execute(g["records"],g["key"])
                out,ref = result[variable],sources[0].dataset[variable]
                if (out.dims!=ref.dims or out.attrs.get("units")!=ref.attrs.get("units") or
                        any(not np.array_equal(out[d],ref[d]) for d in ref.dims)):
                    raise ValueError("A frame operation changed the frozen output grid or unit")
                frames.append(out.isel(flip).values)
            return np.stack(frames)
        result, _ = Executor(context,registry).execute(g['records'],g['key'])
        return np.asarray(result[variable].transpose(*dims))
    if 'regime' not in graph:
        return run(graph)
    from .dynamic_regime_selection import RegimeNode, assign_tree_candidates, build_observable_pair_frame
    tree = RegimeNode(**graph['regime'])
    a,b = [s.dataset[variable].values.ravel() for s in context.sources]
    valid = np.isfinite(a) & np.isfinite(b)
    if core is not None:
        core_mask = np.zeros(context.sources[0].dataset[variable].shape,bool)
        core_mask[:,core,:] = True
        valid &= core_mask.ravel()
    out = np.array(run(graph),dtype=float,copy=True,order="C")
    if counts is not None:
        counts["missing_input_fallback"] = counts.get("missing_input_fallback",0)+int((~valid).sum() if core is None else core_mask.sum()-valid.sum())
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
            assigned, _ = assign_tree_candidates(tree,build_observable_pair_frame(
                a[ix],b[ix],extra=extra(ix) if extra else None))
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


def stream_frozen_graph(paths, variable, graph, output, *, block_frames=4,
                        model_constraints=None, registry=None, progress=None, block_rows=None, reverse_axes=()):
    """Execute an aligned, frozen graph and verify every output slab.

    The input arrays remain on disk. Only a bounded time slab is materialised.
    Unknown operations fail closed; chunking must never change an algorithm.
    """
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError('Positive block_frames required')
    from ecodata.algorithms.platform_search import platform_registry
    registry = registry or platform_registry()
    _validate(graph)
    if set(reverse_axes)-{"lat","lon"}:
        raise ValueError("Only spatial axes may be reversed")
    full_frame, halo = _layout(graph)
    if block_rows is not None and (type(block_rows) is not int or block_rows<3):
        raise ValueError("At least three rows per spatial strip required")
    for branch in graph.get('branches',{}).values():
        _validate(branch)
    for spec in graph.get('mixes',{}).values():
        if (spec.get("operation")!="spatial.blend" or len(spec["parents"])!=2
                or not set(spec["parents"])<=set(graph["branches"]) or not 0<spec["weight"]<1):
            raise ValueError("Invalid frozen group combination")
    counts = {}
    differs = [False] * len(paths)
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
            ds.set_auto_mask(False)
        ref = inputs[0]
        arr = ref.variables[variable]
        dims, shape = arr.dimensions, arr.shape
        if not dims or dims[0] != 'time' or any(d not in ref.variables for d in dims):
            raise ValueError('Explicit leading time and named dimension coordinates required')
        for ds in inputs:
            other = ds.variables[variable]
            if other.dimensions != dims or other.shape != shape:
                raise ValueError('Sources must already have equal dimensions and shapes')
            for d in dims:
                if any(getattr(ref[d],key,None)!=getattr(ds[d],key,None) for key in ("units","calendar")):
                    raise ValueError("Coordinate units or calendar differ")
                if not np.array_equal(ref.variables[d][:], ds.variables[d][:]):
                    raise ValueError('Sources must already have identical coordinate arrays')
            for key in ('units','physical_variable','spatial_semantics','temporal_semantics'):
                if not hasattr(arr,key) or getattr(arr,key) != getattr(other,key,None):
                    raise ValueError('Unknown or conflicting '+key)
        if block_rows and dims!=("time","lat","lon"):
            raise ValueError("Spatial strips require a named time/lat/lon raster")
        if block_rows and full_frame and block_rows<shape[1]:
            raise ValueError("Whole spatial frames required for global filters")
        if full_frame or halo:
            for ds in inputs:
                if (not getattr(ds,"crs",None) or ds.crs!=getattr(ref,"crs",None)
                        or getattr(ds[variable],"physical_definition",None)!=getattr(arr,"physical_definition",None)):
                    raise ValueError("Frame filters require matching coordinate and variable definitions")
        chunks = (min(block_frames,shape[0]),*shape[1:])
        if block_rows:
            chunks = (chunks[0],min(shape[1],block_rows),shape[2])
        with netCDF4.Dataset(str(output), 'w', format='NETCDF4') as dest:
            dest.setncatts({k:ref.getncattr(k) for k in ref.ncattrs()})
            for d, size in zip(dims,shape):
                dest.createDimension(d,size)
                coord = dest.createVariable(d, ref.variables[d].dtype, (d,))
                coord.setncatts({k:ref.variables[d].getncattr(k) for k in ref.variables[d].ncattrs() if k!='_FillValue'})
                coord[:] = ref.variables[d][:]
            target = dest.createVariable(variable, arr.dtype, dims,
                chunksizes=chunks, fill_value=False)
            target.setncatts({k:arr.getncattr(k) for k in arr.ncattrs() if k!='_FillValue'})
            def windows():
                # Preserve numeric digest order when writing spatial strips.
                step = 1 if block_rows or full_frame or halo else block_frames
                for left in range(0,shape[0],step):
                    right = min(left+step,shape[0])
                    if block_rows:
                        for rows,core,dest_rows in _strips(shape[1],block_rows,halo):
                            yield left,right,rows,core,dest_rows
                    else:
                        yield left,right,None,None,None
            for left,right,rows,core,dest_rows in windows():
                read = (slice(left,right),rows,slice(None)) if rows else slice(left,right)
                write = (slice(left,right),dest_rows,slice(None)) if rows else slice(left,right)
                bundles = []
                for i, ds in enumerate(inputs):
                    coords = {d:ds.variables[d][left:right] if d=='time' else ds.variables[d][rows] if rows and d=='lat' else ds.variables[d][:] for d in dims}
                    data = xr.Dataset({variable:(dims,ds.variables[variable][read],
                        {k:ds.variables[variable].getncattr(k) for k in ds.variables[variable].ncattrs() if k!='_FillValue'})},coords=coords,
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
                        t,y,x = np.unravel_index(pos,(right-left,len(coords["lat"]),shape[2]))
                        return dict(latitude=coords["lat"][y],longitude=coords["lon"][x],
                                    month=months[t],hour=hours[t])
                values = np.asarray(predict_frozen(context,registry,graph,counts=counts,extra=extra,core=core,reverse_axes=reverse_axes),dtype=arr.dtype)
                expected = (right-left,*shape[1:])
                if core:
                    values = values[:,core,:]
                    expected = (right-left,dest_rows.stop-dest_rows.start,shape[2])
                if values.shape != expected or not np.isfinite(values).all():
                    raise ValueError('Incomplete/nonfinite frozen deployment output')
                if (model_constraints or {}).get('nonnegative') and (values<0).any():
                    raise ValueError('Nonnegative output gate failed')
                target[write] = values
                dest.sync()
                back = np.asarray(target[write])
                if not np.array_equal(values,back):
                    raise ValueError('Complete slab readback differs')
                for i, bundle in enumerate(bundles):
                    if not differs[i]:
                        field = bundle.dataset[variable].values
                        differs[i] = not np.array_equal(back, field[:,core,:] if core else field, equal_nan=True)
                digest.update(back.tobytes())
                total += values.size
                finite += int(np.isfinite(back).sum())
                blocks += 1
                if progress and (not dest_rows or dest_rows.stop==shape[1]) and (blocks == 1 or right == shape[0] or blocks % 100 == 0):
                    progress(f"冻结方案已写入并回读 {right}/{shape[0]} 帧")
        if total != int(np.prod(shape)):
            raise ValueError("Incomplete grid readback")
        receipt = dict(status='PASS',differs_from_sources=differs,assignment_counts=counts,selection_performed=False,reference_used=False,
            block_rows=block_rows,halo_rows=halo,requires_full_frame=full_frame,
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
