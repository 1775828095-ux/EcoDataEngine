"""Only an executor-proven exact pair may put Detail and a raw channel in one frame."""
from dataclasses import replace
import numpy as np

from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity,_protected
from .raster_reconstruction_task import _utc_declared

KEY="_detail_stack_exact_selected_pair"
SELECT="bridge.select_time"
DETAIL="fusion.spatiotemporal_detail"
STACK="scale.semantic_stack"


def compiler_nodes(records):
    checked=set()
    for k,item in records.items():
        if item["operation"]!=STACK or len(item["parents"])!=2:
            continue
        selectors=[records[parent] for parent in item["parents"]]
        if any(node["operation"]!=SELECT or len(node["parents"])!=1
                or not isinstance(node["parameters"].get("timestamps"),(list,tuple))
                or len(node["parameters"]["timestamps"])!=1 for node in selectors):
            continue
        origins=sorted(records[node["parents"][0]]["operation"] for node in selectors)
        if origins==sorted([DETAIL,"source"]):
            checked.add(k)
    return checked


def actual_snapshot_pair(context,reports):
    if len(context.sources)!=2 or len(reports)!=2 or context.auxiliaries:
        raise ValueError("Exact Detail feature stacking needs two explicitly selected native sources")
    if any(r.get("algorithm")!=SELECT or (r.get("report") or {}).get("selected_steps")!=1
           or (r.get("report") or {}).get("interpolated") is not False for r in reports):
        raise ValueError("Exact Detail feature stacking requires both actual one-label UTC selections")
    verified=[]; ticks=[]; ids=[]; names=[]
    for bundle in context.sources:
        ds=bundle.dataset;name=ds.attrs.get("workflow_field_name")
        field=ds.get(name) if isinstance(name,str) else None
        if (field is None or field.dims!=("time","lat","lon") or field.sizes["time"]!=1
                or field.time.dtype.kind!="M" or np.isnat(field.time.values).any() or not _utc_declared(ds,field)
                or field.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in ds or "time_bnds" in ds
                or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
                or field.attrs.get("data_kind")!="continuous" or not field.attrs.get("physical_variable")
                or not field.attrs.get("units") or not _identity(ds) or _protected(ds.attrs,field.attrs)
                or field.size>262144 or not np.isfinite(field.values).all()
                or ds.attrs.get("crs")!="EPSG:4326"
                or any(coords is None or not np.array_equal(ds[k],coords) for k,coords in
                       (("lat",context.target_lat),("lon",context.target_lon)))):
            raise ValueError("Exact Detail feature stacking needs two finite same-grid physical UTC instants; no invented time or footprint")
        if any(key in field.attrs for key in ("uncertainty_variable","ancillary_variables","recovery_mask","native_temporal_recovery_provenance")):
            raise ValueError("Exact Detail feature stacking cannot discard original uncertainty or input recovery proof")
        ids.append(_identity(ds));names.append(name);ticks.append(field.time.values[0])
        # This is only a rank reduction of the actual requested label. The
        # named numeric field and its actual scalar UTC reach the stack.
        one=ds[[name]].isel(time=0,drop=False)
        if ds.attrs.get("data_role")=="spatiotemporal_reconstruction":
            role=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            one.attrs.update(role)
            one[name].attrs.update(role)
        for axis in ("lat","lon"):
            k=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
            if k and k in ds:
                one[k]=ds[k]
        verified.append(EcoDataBundle(one,bundle.history))
    if len(set(ids))!=2 or len(set(names))!=2 or ticks[0]!=ticks[1]:
        raise ValueError("Exact Detail feature stacking needs separately identified channels at the same real UTC instant")
    return replace(context,sources=tuple(verified))
