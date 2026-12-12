"""Bounded georeferencing of an actually executed Nano feature lattice."""
import numpy as np
import xarray as xr
from pyproj import CRS,Transformer
from pyproj.exceptions import CRSError

from ecodata.core.exceptions import SchemaError
from .galileo_projected_feature_lattice import DIMS,MAX_FEATURES,METHOD,VARIABLE
from .native_nearest_edk import _protected


def plan(context):
    if len(context.sources)!=1 or context.variable!=VARIABLE:
        return None
    src=context.sources[0]
    if not src.history or src.history[-1].method!=METHOD:
        return None
    native=src.dataset
    field=native.get(VARIABLE)
    event=src.history[-1].parameters
    target=context.parameters.get("target_grid")
    if (field is None or field.dims!=DIMS or field.shape[-1]!=128 or field.size>MAX_FEATURES
            or field.dtype.kind!="f" or field.attrs.get("units")!="1" or field.attrs.get("physical_variable")
            or native.attrs.get("algorithm")!=METHOD or native.attrs.get("processing_stage")!="feature_extraction"
            or native.attrs.get("reference_group")!="SRTM" or set(event.get("groups",()))!={"SRTM"}
            or not np.array_equal(field.embedding,np.arange(128)) or not np.isfinite(field).all()
            or set(field.coords)!={"feature_y","feature_x","embedding","y","x"} or _protected(native.attrs,field.attrs)):
        raise SchemaError("Nano feature CRS needs an actual complete native projected SRTM feature lattice")
    if (not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"x","y"}
            or not native.attrs.get("crs") or not target.attrs.get("crs") or _protected(target.attrs)
            or not context.parameters.get("target_crs") or context.parameters.get("resampling")!="bilinear"):
        raise SchemaError("Nano feature CRS requires explicit geometry-only projected metre target and bounded bilinear resampling")
    try:
        orig=CRS.from_user_input(native.attrs["crs"])
        dest=CRS.from_user_input(context.parameters["target_crs"])
        declared=CRS.from_user_input(target.attrs["crs"])
    except (CRSError,ValueError,TypeError) as exc:
        raise SchemaError("Nano feature warp needs valid explicit projected metre CRSs") from exc
    if (orig.equals(dest) or not dest.equals(declared)
            or any(not crs.is_projected or any(axis.unit_conversion_factor!=1. for axis in crs.axis_info[:2])
                   for crs in (orig,dest))):
        raise SchemaError("Nano feature warp needs genuinely distinct explicit metre CRSs")
    px,res=event.get("patch_size"),event.get("input_resolution_m")
    if type(px) is not int or type(res) is not int or min(px,res)<1:
        raise SchemaError("Nano feature warp needs the actual native token stride")
    stride=px*res
    for axis,fd in (("y","feature_y"),("x","feature_x")):
        v,w=native[axis],target[axis]
        if (v.dims!=(fd,) or w.dims!=(axis,) or min(len(v),len(w))<2
                or v.attrs.get("units")!="m" or w.attrs.get("units")!="m"
                or v.dtype.kind not in "fiu" or w.dtype.kind not in "fiu"
                or not np.isfinite(v).all() or not np.isfinite(w).all()
                or not np.allclose(np.diff(v),stride,atol=1e-7,rtol=0)
                or not np.all(np.diff(w)>0) or not np.allclose(np.diff(w),float(w[1]-w[0]),atol=1e-7,rtol=0)):
            raise SchemaError("Nano feature warp needs finite true native and destination metre lattices")
    if len(target.x)*len(target.y)*128>MAX_FEATURES:
        raise SchemaError("Nano feature projected result exceeds bounded token work")
    # Metric inverse checks both the center and the four actual pixel edges;
    # reject all output whose interpolation footprint would leave source support.
    inverse=Transformer.from_crs(dest,orig,always_xy=True)
    xx,yy=np.meshgrid(target.x.values,target.y.values)
    dx=float(target.x[1]-target.x[0]);dy=float(target.y[1]-target.y[0])
    qx,qy=inverse.transform(xx,yy)
    if not np.isfinite(qx).all() or not np.isfinite(qy).all() or (
            qx.min()<native.x.values[0] or qx.max()>native.x.values[-1]
            or qy.min()<native.y.values[0] or qy.max()>native.y.values[-1]):
        raise SchemaError("Nano feature warp cannot extrapolate beyond real native feature centres")
    corners=[]
    for shiftx in (-dx/2.,dx/2.):
        for shifty in (-dy/2.,dy/2.):
            u,v=inverse.transform(xx+shiftx,yy+shifty)
            corners.append(u.min()>=native.x.values[0]-stride/2. and u.max()<=native.x.values[-1]+stride/2.
                           and v.min()>=native.y.values[0]-stride/2. and v.max()<=native.y.values[-1]+stride/2.)
    if not all(corners) or (np.isin(qx,native.x).all() and np.isin(qy,native.y).all()):
        raise SchemaError("Nano feature warp needs a genuine supported new projected target footprint")
    return field,target,orig,dest,stride,dy,dx


def warp(context,spec,proof,started):
    from rasterio.transform import Affine
    from rasterio.warp import reproject,Resampling
    from .open_source_spatial import finish

    f,g,src,dst,stride,dy,dx=proof
    a=Affine.translation(float(f.x[0])-stride/2.,float(f.y[-1])+stride/2.)@Affine.scale(stride,-stride)
    b=Affine.translation(float(g.x[0])-dx/2.,float(g.y[-1])+dy/2.)@Affine.scale(dx,-dy)
    src_values=np.moveaxis(f.values[::-1,:,:],-1,0).copy()
    out=np.full((128,len(g.y),len(g.x)),np.nan,dtype="float32")
    reproject(src_values,out,src_transform=a,src_crs=src.to_wkt(),src_nodata=np.nan,dst_transform=b,dst_crs=dst.to_wkt(),
              dst_nodata=np.nan,resampling=Resampling.bilinear,num_threads=1)
    if not np.isfinite(out).all():
        raise SchemaError("Bounded Nano feature reprojection did not produce complete feature vectors")
    values=np.moveaxis(out[:,::-1,:],0,-1)
    attrs=dict(source_role="learned_feature",spatial_semantics="nonphysical_feature_lattice",not_native_encoder_output="true",
        not_an_observation_or_areal_statistic="true",galileo_original_crs=src.to_string())
    ds=xr.Dataset({VARIABLE:(DIMS,values,{**f.attrs,**attrs})},
        coords=dict(feature_y=np.arange(len(g.y)),feature_x=np.arange(len(g.x)),embedding=f.embedding,
            y=("feature_y",g.y.values,dict(g.y.attrs)),x=("feature_x",g.x.values,dict(g.x.attrs))),
        attrs=dict(attrs,crs=dst.to_string()))
    return finish(context,spec,ds,dict(verified_actual_native_galileo_CRS_warp=True,method="bilinear",
        original_projected_CRS=src.to_string(),target_projected_CRS=dst.to_string(),
        genuine_new_projected_positions=True,raw_physical_observation_output=False,supported_original_feature_geometry=True),started)
