"""Verified projected Galileo tokens: operate per feature, never create physical fields."""
import numpy as np
import xarray as xr
from pyproj import CRS
from pyproj.exceptions import CRSError

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _protected

METHOD = "features.galileo_nano"
VARIABLE = "galileo_embedding"
DIMS = ("feature_y","feature_x","embedding")
POOLS = {"spatial.xarray_mean":"mean","spatial.xarray_min":"min","spatial.xarray_max":"max","spatial.xarray_median":"median"}
CENTRES = {"spatial.nearest":"nearest","spatial.regrid.nearest":"nearest","spatial.regrid.bilinear":"linear",
           "spatial.bilinear":"linear","raster_task.spatial.nearest":"nearest","spatial.xarray_cubic":"cubic",
           "raster_task.spatial.xarray_cubic":"cubic"}
MAX_FEATURES = 2_000_000


def _checked_crs(value):
    if not value:
        raise SchemaError("Galileo features require a declared original and target CRS")
    try:
        return CRS.from_user_input(value)
    except (CRSError, ValueError, TypeError) as error:
        raise SchemaError("Galileo features require valid original and target CRSs") from error


def native_features(context):
    if not context.sources or context.variable!=VARIABLE:
        return None
    source=context.sources[0]
    native=source.dataset
    end=source.history[-1] if source.history else None
    field=native.get(VARIABLE)
    if not end or end.method!=METHOD:
        return None
    if (field is None or field.dims!=DIMS or field.dtype.kind!="f"
            or field.shape[-1]!=128 or field.size>MAX_FEATURES or not np.isfinite(field.values).all()
            or field.attrs.get("units")!="1" or field.attrs.get("physical_variable")
            or native.attrs.get("algorithm")!=METHOD or native.attrs.get("processing_stage")!="feature_extraction"
            or native.attrs.get("reference_group")!="SRTM" or set(end.parameters.get("groups",()))!={"SRTM"}
            or any(k in native.coords or k in native.variables for k in ("time","lat","lon","time_bounds"))
            or _protected(native.attrs,field.attrs) or not np.array_equal(field.embedding,np.arange(128))
            or not set(field.coords)=={"feature_y","feature_x","embedding","x","y"}):
        raise SchemaError("Scoped feature spatial processing needs actual complete nonphysical native SRTM Nano tokens")
    return field,native,end


def projected_geometry(context):
    original=native_features(context)
    if original is None:
        return None
    f,native,end=original
    crs=_checked_crs(native.attrs.get("crs"))
    if not crs.is_projected or any(axis.unit_conversion_factor!=1. for axis in crs.axis_info[:2]):
        raise SchemaError("Galileo token coordinates require the actual original projected metre CRS")
    patch,res=end.parameters.get("patch_size"),end.parameters.get("input_resolution_m")
    if type(patch) is not int or type(res) is not int or min(patch,res)<1:
        raise SchemaError("Galileo token stride needs the original actually executed model patch settings")
    stride=patch*res
    for axis,feature in (("y","feature_y"),("x","feature_x")):
        n=native[axis]
        if (n.dims!=(feature,) or n.attrs.get("units")!="m" or len(n)<2 or n.dtype.kind not in "fiu"
                or not np.isfinite(n).all() or not np.allclose(np.diff(n),stride,rtol=1e-9,atol=1e-7)
                or not np.array_equal(f[feature],np.arange(len(n)))):
            raise SchemaError("Galileo feature geometry needs finite ascending labelled metre axes and real native token stride")
    return f,crs


def scope(context, algorithm):
    if len(context.sources)!=1 or algorithm not in {*POOLS,*CENTRES}:
        return None
    actual=projected_geometry(context)
    if actual is None:
        return None
    field,crs=actual
    target=context.parameters.get("target_grid")
    if (not isinstance(target,xr.Dataset) or set(target.coords)!={"y","x"} or target.data_vars
            or _protected(target.attrs) or not target.attrs.get("crs")):
        raise SchemaError("Galileo feature processing requires explicit geometry-only projected x/y target grid")
    if not crs.equals(_checked_crs(target.attrs["crs"])):
        raise SchemaError("Galileo token coordinates and target must use the same actual projected metre CRS")
    if (CENTRES.get(algorithm)=="cubic" and
            (min(field.sizes["feature_y"],field.sizes["feature_x"])<4
             or all(np.isin(target[axis],field[axis]).all() for axis in ("y","x")))):
        raise SchemaError("Galileo cubic needs at least four original centres per axis and genuinely new interior token positions")
    checked=[]
    for axis in ("y","x"):
        n,t=field[axis],target[axis]
        if (t.dims!=(axis,) or t.attrs.get("units")!="m"
                or len(t)<2 or t.dtype.kind not in "fiu" or not np.isfinite(t).all()
                or not np.all(np.diff(t)>0)):
            raise SchemaError("Galileo feature geometry needs finite ascending labelled metre axes and real native token stride")
        if algorithm in POOLS:
            if len(n)%2 or len(t)*2!=len(n) or not np.allclose(t,n.values.reshape(-1,2).mean(axis=1),atol=1e-7,rtol=0):
                raise SchemaError("Galileo feature pooling requires complete aligned 2x2 native token bins")
        elif float(t.min())<float(n.min()) or float(t.max())>float(n.max()):
            raise SchemaError("Galileo feature centre interpolation cannot extrapolate beyond original token centres")
        checked.append(np.array_equal(t,n))
    if all(checked) or len(target.x)*len(target.y)*128>MAX_FEATURES:
        raise SchemaError("Galileo feature geometry must request different bounded token positions")
    return field,target


def result(context,spec,scoped,started):
    import xarray_regrid  # noqa: F401
    from .open_source_spatial import finish

    field,target=scoped
    a=field.swap_dims({"feature_y":"y","feature_x":"x"}).drop_vars(["feature_y","feature_x"])
    if spec.id in POOLS:
        method=POOLS[spec.id]
        z=a.regrid.stat(target,method=method,skipna=False)
        shape=(len(target.y),2,len(target.x),2,128)
        tmp=field.values.reshape(shape)
        statistic={"mean":np.mean,"min":np.min,"max":np.max,"median":np.median}[method]
        oracle=statistic(tmp,axis=(1,3))
        if not np.allclose(z,oracle,atol=1e-6,rtol=0):
            raise SchemaError("Galileo feature pool disagrees with full verified native token bins")
    else:
        method=CENTRES[spec.id]
        z=getattr(a.regrid,method)(target)
    if (z.dims!=("y","x","embedding") or not np.array_equal(z.embedding,field.embedding)
            or not np.array_equal(z.x,target.x) or not np.array_equal(z.y,target.y) or not np.isfinite(z).all()):
        raise SchemaError("Galileo token processing must preserve all finite ordered embedding coordinates and requested metre positions")
    ds=xr.Dataset({VARIABLE:(DIMS,np.asarray(z),dict(field.attrs))},
        coords={"feature_y":np.arange(len(z.y)),"feature_x":np.arange(len(z.x)),"embedding":field.embedding,
                "y":("feature_y",target.y.values,dict(target.y.attrs)),"x":("feature_x",target.x.values,dict(target.x.attrs))})
    role=dict(source_role="learned_feature",spatial_semantics="nonphysical_feature_lattice",
        galileo_spatial_feature_transform=method,not_native_encoder_output="true",
        not_an_observation_or_areal_statistic="true")
    ds.attrs.update(role);ds[VARIABLE].attrs.update(role)
    return finish(context,spec,ds,dict(verified_live_galileo_feature_spatial_method=method,
        per_embedding_coordinate=True,raw_physical_observation_output=False,new_official_encoder_output=False,
        original_native_spacing_verified=True,temporal_extrapolation=False),started)


def point_scope(context):
    if context.variable!=VARIABLE or not context.sources:
        return None
    source=context.sources[0]
    if not source.history or source.history[-1].method!=METHOD:
        return None
    f,crs=projected_geometry(context)
    method=context.parameters.get("method","linear")
    if len(context.sources)!=2 or method not in {"linear","nearest"}:
        raise SchemaError("Galileo point sampling needs a separate projected point-geometry parent and explicit linear or nearest method")
    points=context.sources[1].dataset
    if (set(points.coords)!={"point","x","y"} or points.data_vars or _protected(points.attrs,points.point.attrs)
            or not points.attrs.get("crs") or not crs.equals(_checked_crs(points.attrs["crs"]))
            or set(points.dims)!={"point"} or not 0<points.sizes["point"]<=MAX_FEATURES//128
            or not points.get_index("point").is_unique):
        raise SchemaError("Galileo native features can be sampled only at uniquely identified geometry-only points in the same explicit metric CRS")
    for axis in ("y","x"):
        w=points[axis]
        if (w.dims!=("point",) or w.dtype.kind not in "fiu" or w.attrs.get("units")!="m"
                or _protected(w.attrs) or not np.isfinite(w).all()
                or w.min()<f[axis].min() or w.max()>f[axis].max()):
            raise SchemaError("Galileo feature sample locations must be actual projected metres inside original token centres, with no extrapolation")
    if len(set(zip(points.x.values,points.y.values))) != points.sizes["point"]:
        raise SchemaError("Galileo feature point geometry cannot double-count duplicate locations")
    return f,points,crs,method


def point_result(context,spec,proof,started):
    from .open_source_spatial import finish

    f,p,crs,method=proof
    a=f.swap_dims({"feature_y":"y","feature_x":"x"}).drop_vars(["feature_y","feature_x"])
    z=a.interp(y=p.y,x=p.x,method=method)
    if (z.dims!=("point","embedding") or not np.array_equal(z.embedding,f.embedding)
            or not np.array_equal(z.x,p.x) or not np.array_equal(z.y,p.y) or not np.isfinite(z).all()):
        raise SchemaError("Galileo point sampling must return all original embedding channels at the actual supported points")
    role=dict(source_role="learned_feature",spatial_semantics="nonphysical_feature_point_sample",
        not_native_encoder_output="true",not_an_observation_or_areal_statistic="true")
    output=xr.Dataset({VARIABLE:z.assign_attrs({**f.attrs,**role})},attrs={**role,"crs":crs.to_string()})
    return finish(context,spec,output,dict(verified_live_galileo_point_feature_sample=method,
        per_embedding_coordinate=True,raw_physical_observation_output=False,new_official_encoder_output=False),started)


def smooth_scope(context):
    """A local feature statistic never smooths across embedding coordinates."""
    if len(context.sources)!=1:
        return None
    checked=projected_geometry(context)
    if checked is None:
        return None
    field,crs=checked
    target=context.parameters.get("target_grid")
    if (min(field.sizes["feature_y"],field.sizes["feature_x"])<3
            or context.target_lat is not None or context.target_lon is not None):
        raise SchemaError("Galileo median filter needs the complete native metric lattice, with at least 3x3 tokens")
    if target is not None and (not isinstance(target,xr.Dataset) or target.data_vars
            or set(target.coords)!={"y","x"} or _protected(target.attrs,target.x.attrs,target.y.attrs)
            or not crs.equals(_checked_crs(target.attrs.get("crs")))
            or any(target[axis].dims!=(axis,) or target[axis].attrs.get("units")!="m"
                   or not np.array_equal(target[axis],field[axis]) for axis in ("y","x"))):
        raise SchemaError("Galileo median filter cannot change native metric token geometry or read observation data")
    return field


def smooth(context,spec,field,started):
    from scipy.ndimage import median_filter
    from .open_source_spatial import finish

    z=median_filter(field.values,size=(3,3,1),mode="reflect")
    role=dict(source_role="learned_feature",spatial_semantics="nonphysical_feature_lattice",
              not_native_encoder_output="true",not_an_observation_or_areal_statistic="true",
              galileo_spatial_feature_transform="local_3x3_componentwise_median")
    out=xr.Dataset({VARIABLE:field.copy(data=z).assign_attrs({**field.attrs,**role})},attrs=role)
    return finish(context,spec,out,dict(verified_live_galileo_feature_spatial_method="local_3x3_componentwise_median",
        per_embedding_coordinate=True,raw_physical_observation_output=False,new_official_encoder_output=False,
        original_native_spacing_verified=True,physical_grid_area_statistic=False),started)
