"""Keep separately identified modeled peers separate from the data used by A."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.fusion.workflow_uncertainty import _same_support
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity
from .raster_reconstruction_task import _utc_declared

QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
QUANTILE={QDM,DQM}
UNIVERSAL="station.pykrige_universal"
B="fusion.primary_weighted_mean"
KEY="_executor_verified_original_primary_peer"
MODEL={"simulation","forecast","model","model_estimate"}


def compile_edge(records,row,ctx):
    if row["operation"]!=B or len(row["parents"])!=2:
        return None
    parents=[records[k] for k in row["parents"]]
    for side,a in enumerate(parents):
        if (a["operation"] not in (QUANTILE|{UNIVERSAL}) or len(a["parents"])!=1
                or parents[1-side]["operation"]!="source"):continue
        left=records[a["parents"][0]]
        if left["operation"]!="source":continue
        ix=int(left["parameters"]["source"][6:]);d=ctx.sources[ix].dataset;f=d.get(ctx.variable)
        if f is None or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K":continue
        if a["operation"] in QUANTILE:
            if (f.dims!=("time","lat","lon") or min(f.shape[1:])<3
                    or not 2<=f.time.size<=192 or f.size>200_000
                    or f.attrs.get("temporal_semantics")!="interval_mean" or d.attrs.get("source_role") not in MODEL):
                continue
        elif (f.dims!=("lat","lon") or f.size>100_000 or ctx.observations is None or not _identity(ctx.observations)
                or ctx.observations.attrs.get("source_role") not in {"measured","observation","station_observations","observations"}):
            continue
        return (side,ix,a["operation"])
    return None


def check(ctx,source,plan,parents):
    side,_,method=plan
    active,peer=ctx.sources[side],ctx.sources[1-side]
    original,d,g=source.dataset,active.dataset,peer.dataset
    f,p=d.get(ctx.variable),g.get(ctx.variable)
    event=active.history[-1] if active.history else None
    meta=parents[side]
    separate={_identity(original)}
    if ctx.observations is not None:
        separate.add(_identity(ctx.observations))
    earlier=ctx.parameters.get("prior_resources") or {}
    for name in ("historical_simulation","training_reference"):
        for x in (ctx.parameters.get(name),earlier.get(name)):
            if hasattr(x,"attrs"):
                separate.add(_identity(x))
    if (source.history or peer.history or not _identity(original) or _identity(original)!=_identity(d)
            or not _identity(g) or _identity(g) in separate
            or f is None or p is None or f.size>2_000_000 or p.size>2_000_000
            or not event or event.method!=method or meta.get("algorithm")!=method
            or not np.isfinite(f).all() or not np.isfinite(p).all()
            or _held(d,f) or _held(g,p) or not _utc_declared(d,f) or not _utc_declared(g,p)
            or g.attrs.get("source_role") not in MODEL
            or p.attrs.get("source_role",g.attrs["source_role"]) not in MODEL
            or any(m.get("ecodata_resource_provenance") not in (None,*MODEL) for m in (g.attrs,p.attrs))
            or any(m.get(k) for m in (g.attrs,p.attrs) for k in ("bias_adjustment_applied","fusion_method","calibration_signature","station_interpolation_origin"))
            or not f.attrs.get("physical_definition") or f.attrs.get("units")!=p.attrs.get("units")):
        raise SchemaError("Fixed weighting needs one live validated estimate and a separate independent original model on the same UTC and physical support, not training or held data")
    _same_support(d,f,g,p)
    if f.attrs.get("spatial_semantics")=="cell_mean" or any(
            x[k].attrs.get("bounds") or x[k].encoding.get("bounds") for k in ("lat","lon") for x in (f,p)):
        from .raster_reconstruction_task import grid_edges

        for k in ("lat","lon"):
            if (any((q[k].attrs.get("bounds") or q[k].encoding.get("bounds")) not in q for q in (d,g))
                    or not np.array_equal(grid_edges(d,k),grid_edges(g,k))):
                raise SchemaError("Fixed weighting needs the same actual declared cell footprints when either input has mutable spatial bounds")
    audit=meta.get("report") or {}
    if method in QUANTILE:
        from .semantic_interval_residual import bounds

        bo,bp=bounds(d,f),bounds(g,p)
        if (d.attrs.get("bias_adjustment_applied")!=method or audit.get("test_used_for_fitting") is not False
                or audit.get("training_application_overlap")!=0 or not audit.get("training_end")
                or np.datetime64(audit["training_end"])>=bo[0,0] or not np.array_equal(bo,bp)):
            raise SchemaError(f"{method.rsplit('_',1)[-1].upper()} weighting requires disjoint earlier calibration and exactly matching real UTC mean windows")
    elif (d.attrs.get("station_interpolation_origin")!=UNIVERSAL or f.dims!=("lat","lon")
            or f.attrs.get("spatial_semantics")!="point_estimate" or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.time.dims or audit.get("verified_observation_epoch")!=str(f.time.values)
            or "z" in f.coords or "pressure" in f.coords
            or any(x.time.attrs.get("bounds") or x.time.encoding.get("bounds") or "time_bounds" in ds
                   for ds,x in ((d,f),(g,p)))):
        raise SchemaError("Universal weighting needs true same-instant physically matched two-dimensional point estimates")
    return dict(independent_original_same_support_model_peer=True,actual_upstream_estimate=method,
                upstream_or_training_source_reused=False,independent_measured_peer_created=False)
