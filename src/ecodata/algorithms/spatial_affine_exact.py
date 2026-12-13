"""One checked actual UTC model raster through a spatial transform into station affine."""
from dataclasses import dataclass,replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .raster_reconstruction_task import _selection_context,_utc_declared

ACTIONS={"raster_task.spatial.xarray_cubic","raster_task.spatial.bilinear","spatial.bilinear","spatial.xarray_cubic",
         "spatial.regrid.conservative","spatial.xarray_max","spatial.regrid.bilinear","spatial.nearest","spatial.xarray_mean"}
COMPILED="_same_epoch_spatial_affine_compiled"
TOKEN="_same_epoch_spatial_affine_live"
VERIFY="_certified_station_affine_actually_modeled_area"
NATIVE_NAMED="_scoped_named_snapshot_affine_roots"
NATIVE_SNAPSHOT_INPUTS={
    "raster_task.nonnegative","bridge.points_to_grid","raster_task.fusion.idw",
    "fusion.primary_weighted_mean","constraint.declared_range_projection","spatial.regrid.nearest",
    "quality.robust_spike_mask","raster_task.station.pykrige_ordinary","spatial.median_filter",
}
_MODEL={"simulation","forecast","model_estimate","model"}
_MEASURED={"measured","observations","observation","station_observations"}


@dataclass(frozen=True)
class ConfirmedSpatialAffine:
    operation: str
    epoch: str
    a_support: str


def compilation(row,records):
    if len(row["parents"])!=1:
        return None
    parent=records[row["parents"][0]]
    if parent["operation"] not in ACTIONS or len(parent["parents"])!=1:
        return None
    raw=records[parent["parents"][0]]
    if raw["operation"]!="source":
        return None
    return parent["operation"],int(raw["parameters"]["source"][6:])


def native_named_compilation(row,records):
    if len(row["parents"])!=1:
        return None
    predecessor=records[row["parents"][0]]
    if predecessor["operation"] not in NATIVE_SNAPSHOT_INPUTS:
        return None
    roots=[records[k] for k in predecessor["parents"]]
    if not roots or any(r["operation"]!="source" for r in roots):
        return None
    return tuple(int(r["parameters"]["source"][6:]) for r in roots)


def check_named_independence(context, originals, indexes):
    measured=context.parameters.get("calibration_observations")
    if measured is None:
        return
    calibration=_identity(measured)
    originals=[_identity(originals[i].dataset) for i in indexes]
    if not calibration or not all(originals) or len(set(originals))!=len(originals) or calibration in originals:
        raise SchemaError("Named station affine requires distinct original models and an independent measured calibration identity")


def _raw_stat(field):
    return field is not None and field.attrs.get("physical_variable")=="air_temperature" and field.attrs.get("units")=="K"


def _original_model(source,field):
    return (source.attrs.get("source_role") in _MODEL and not any(attrs.get(key)
            for attrs in (source.attrs,field.attrs) for key in ("algorithm_id","fusion_method","calibration_signature",
                "bias_adjustment_applied","modelled_cell_mean_under_uniform_station_affine")))


def _clock(ds, f):
    t=f.coords.get("time")
    if (t is None or t.dtype.kind!="M" or t.size!=1 or t.dims not in ((),("time",))
            or np.isnat(t.values).any() or not _utc_declared(ds,f)
            or t.attrs.get("bounds") or t.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds.variables)
            or f.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError("Spatial affine needs one actual verified UTC instant, not multiple dates or an interval")
    return np.asarray(t.values).reshape(-1)[0]


def _plane(d,f):
    if (f.dims not in (("lat","lon"),("time","lat","lon")) or set(f.coords)!={"lat","lon","time"}
            or min(d.sizes.get("lat",0),d.sizes.get("lon",0))<2 or f.size>65_536
            or not np.isfinite(f).all() or not (f>0).all() or d.attrs.get("crs")!="EPSG:4326"
            or not _identity(d) or _protected(d.attrs,f.attrs)
            or any(t in d.variables and t!=f.name for t in (*_ROLE_LABELS,"dataset_split")) or not all(
                d[k].dims==(k,) and d[k].dtype.kind in "fiu" and np.isfinite(d[k]).all() and
                np.all(np.diff(d[k].values)>0) and np.max(abs(d[k].values))<=n
                for k,n in (("lat",90),("lon",180)))):
        raise SchemaError("Spatial affine needs a finite original 2-D modeled temperature field or its exact singleton UTC output")


def bind(context, original_sources, scope, parent_metadata):
    if scope is None:
        return context
    method,index=scope
    original=original_sources[index]
    source=original.dataset
    src=source.get(context.variable)
    if not _raw_stat(src):
        return context
    model=context.sources[0].dataset
    actual=model[context.variable]
    measured=context.parameters.get("calibration_observations")
    if measured is None and "time" not in actual.dims:
        return context   # unchanged legacy scalar entry; no new scope receipt
    if parent_metadata.get("algorithm")!=method or original.history or not _original_model(source,src):
        raise SchemaError("Spatial affine singleton needs the actual live spatial parent from an original model")
    identity=_identity(source)
    names=[_identity(obj) for obj in (model,measured) if hasattr(obj,"attrs")]
    if (len(names)!=2 or not identity or names[0]!=identity or names[1] in ("",identity)
            or measured.attrs.get("source_role") not in _MEASURED or _protected(measured.attrs)):
        raise SchemaError("Spatial affine needs independently identified original measured stations, never the model or protected labels")
    def normalized(key):
        return np.char.lower(np.char.strip(np.asarray(measured[key]).astype(str)))
    if (any(np.isin(normalized(key),list(_PROTECTED)).any() for key in (*_ROLE_LABELS,"dataset_split") if key in measured)
            or "split" not in measured or not np.all(normalized("split")=="train")):
        raise SchemaError("Spatial affine cannot use mixed protected or held station rows; a distinct all-training source is required")
    for d,f in ((source,src),(model,actual)):
        _plane(d,f)
    epoch=_clock(source,src)
    if _clock(model,actual)!=epoch:
        raise SchemaError("Live spatial output UTC differs from the original model")
    for attr in ("units","physical_variable","physical_definition"):
        if actual.attrs.get(attr)!=src.attrs.get(attr):
            raise SchemaError("Spatial affine source and output quantities differ")
    support=actual.attrs.get("spatial_semantics")
    if support not in {"grid_estimate","point_estimate","cell_mean","cell_max"}:
        raise SchemaError("Spatial affine needs actual modeled centres, cell means or model maxima, not measurements")
    g=context.parameters.get("target_grid")
    if (not isinstance(g,xr.Dataset) or g.attrs.get("crs")!="EPSG:4326" or not _identity(g)
            or _identity(g) in {identity,names[1]} or _protected(g.attrs) or "time" in g.coords or
            any(k not in g.coords or not np.array_equal(g[k],model[k]) for k in ("lat","lon"))):
        raise SchemaError("Spatial affine cannot infer a geometry or replace the actual verified target grid")
    allowed={g[k].attrs.get("bounds") or g[k].encoding.get("bounds") for k in ("lat","lon")}
    if set(g.data_vars)-allowed:
        raise SchemaError("Spatial affine target may only contain approved geometry, not unknown numerical columns")
    if (any(model[k].min()<source[k].min() or model[k].max()>source[k].max() for k in ("lat","lon"))
            or not any(not np.array_equal(source[k],model[k]) for k in ("lat","lon"))
            or (parent_metadata.get("report") or {}).get("boundary_extended_pixels",0)!=0):
        raise SchemaError("Spatial affine needs distinct target centres within original model support without extrapolation")
    if method=="spatial.xarray_mean":
        if src.attrs.get("spatial_semantics")!="grid_estimate" or support!="grid_estimate":
            raise SchemaError("Mean-to-affine needs actual complete original model centre samples, not a claimed area or point measurement")
        halves=[]
        for dim in ("lat","lon"):
            old,new=source[dim].values,model[dim].values
            n,r=divmod(len(old),len(new))
            if (r or n<2 or not np.allclose(np.diff(old),np.diff(old)[0],rtol=0,atol=1e-10)
                    or not np.allclose(new,old.reshape(-1,n).mean(1),rtol=0,atol=1e-10)):
                raise SchemaError("Mean-to-affine needs complete regular native sample blocks, without unsupported cells")
            halves.append(n)
        native=np.asarray(src).reshape(source.sizes["lat"],source.sizes["lon"])
        expected=native.reshape(model.sizes["lat"],halves[0],model.sizes["lon"],halves[1]).mean((1,3))
        if not np.allclose(actual.values.reshape(expected.shape),expected,atol=1e-9,rtol=0):
            raise SchemaError("Mean-to-affine source differs from the live mean of its actual native centre samples")
    if method=="spatial.regrid.conservative":
        from .prior_graph_replay import _center_bounds
        if support!="cell_mean" or src.attrs.get("spatial_semantics")!="cell_mean":
            raise SchemaError("Affine after conservative requires the actual original and destination cell means")
        from .raster_reconstruction_task import overlap_weights
        from ecodata.core.schemas import EcoDataBundle
        checked_bounds = {}
        weights = {}
        for axis in ("lat","lon"):
            for d in (source,g):
                name=d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds")
                if not name or name not in d:
                    raise SchemaError("Affine after conservative needs explicit original and destination cell bounds")
            prior,goal=(_center_bounds(d,axis) for d in (source,g))
            computed=_center_bounds(model,axis,generated=True)
            if (not np.allclose(goal,computed,rtol=0,atol=1e-9) or goal.min()<prior.min()-1e-9 or goal.max()>prior.max()+1e-9):
                raise SchemaError("Live conservative product differs from the full actual target footprint")
            name=g[axis].attrs.get("bounds") or g[axis].encoding.get("bounds")
            checked_bounds[axis]=name
            weights[axis]=overlap_weights(np.r_[prior[:,0],prior[-1,1]], np.r_[goal[:,0],goal[-1,1]],latitude=axis=="lat")
        native=src.values if src.ndim==2 else src.values[0]
        actual_plane=actual.values if actual.ndim==2 else actual.values[0]
        expect=weights["lat"] @ native @ weights["lon"].toarray().T
        if not np.allclose(expect,actual_plane,rtol=0,atol=1e-8):
            raise SchemaError("Live conservative result does not match explicit original and target spherical cell overlaps")
        # Adapter may drop the variable declaring the bounds. Restore only
        # after checking both original footprints and computed values.
        model=model.copy(deep=False)
        for axis,name in checked_bounds.items():
            model[name]=g[name]
            model[axis].attrs=dict(model[axis].attrs,bounds=name)
        context=replace(context,sources=(EcoDataBundle(model,context.sources[0].history),))
    checked=_selection_context(context)
    return replace(checked,parameters={**checked.parameters,TOKEN:ConfirmedSpatialAffine(method,str(epoch),support)})


def qualified_native_area(context,source,field,epoch,station_id,slope,intercept):
    """A bounded model cell mean transformed by one verified uniform scalar relation."""
    if (context.sources[0].history or not _raw_stat(field) or field.attrs.get("spatial_semantics")!="cell_mean"
            or not _original_model(source,field) or not _identity(source)
            or not station_id or station_id.strip().casefold()==_identity(source) or _protected(source.attrs,field.attrs)
            or epoch is None or not np.isfinite([slope,intercept]).all() or slope<=0
            or context.model_constraints.get("nonnegative") is True):
        return None
    from .prior_graph_replay import _center_bounds
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
    if any(meta.get("areal_support_status")==UNVERIFIED_CENTRE_SUPPORT for meta in (source.attrs,field.attrs)):
        return None
    try:
        _plane(source,field)
        when=_clock(source,field)
        if when!=epoch or not np.isfinite(slope*field.values+intercept).all() or np.any(slope*field.values+intercept<=0):
            return None
        for k in ("lat","lon"):
            ref=source[k].attrs.get("bounds") or source[k].encoding.get("bounds")
            if ref not in source or source[ref].dims[0]!=k:
                return None
            _center_bounds(source,k)
    except (ValueError,SchemaError,TypeError,AttributeError,KeyError,IndexError):
        return None
    return dict(original_support="complete_native_model_cell_mean", output_support="affine_modelled_cell_mean",
                uniform_affine_only=True, no_area_measurements_inferred=True, original_identity=_identity(source),
                distinct_station_identity=station_id,utc=str(when))
