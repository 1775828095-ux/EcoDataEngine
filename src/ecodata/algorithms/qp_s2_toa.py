"""One native L1C TOA blue area QP path; no station or ground-to-TOA inference."""
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .galileo_s2_radiometry import official_s2_band_scale
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights

BLUE = "sentinel2_blue_top_of_atmosphere_reflectance"
ALIGN = "s2_l1c_registered_acquisition"
SUPPORT = "co_registered_toa_native_pixel_area"
OPERATOR = "verified_spherical_cell_area"
RECEIPT = "verified_native_toa_blue_pixel_qp"
_METHODS = {"downscale.constrained_baseline", "downscale.peak_aware",
            "downscale.adaptive_smoothing", "downscale.adaptive_peak_constraint"}
_EPS = 1.e-10


def _epoch(grid, field):
    t = field.coords.get("time")
    if (field.dims != ("time","lat","lon") or t is None or set(field.coords) != {"time","lat","lon"}
            or t.dims != ("time",) or t.size != 1 or t.dtype.kind != "M" or np.isnat(t.values).any()
            or not _utc_declared(grid,field) or field.attrs.get("temporal_semantics") != "instantaneous"
            or t.attrs.get("bounds") or t.encoding.get("bounds") or {"time_bounds","time_bnds"} & set(grid)
            or grid.attrs.get("crs") != "EPSG:4326" or not _identity(grid) or _protected(grid.attrs,field.attrs)):
        raise SchemaError("L1C optical QP needs one original instantaneous UTC WGS84 observation with identified provenance")
    return t.values.astype("datetime64[ns]")[0]


def _axis(grid, axis):
    coord = grid.coords.get(axis)
    name = (coord.attrs.get("bounds") or coord.encoding.get("bounds")) if coord is not None else None
    if (coord is None or coord.dims != (axis,) or coord.size < 2 or not name or name not in grid
            or grid[name].ndim != 2 or grid[name].dims[0] != axis or grid[name].dtype.kind not in "fiu"):
        raise SchemaError("L1C optical QP needs explicit native and target pixel-area bounds")
    vals = grid_edges(grid,axis)
    if (abs(vals).max() > (90 if axis == "lat" else 180)
            or not np.allclose(coord, (vals[1:]+vals[:-1])*.5, rtol=0, atol=_EPS)
            or not np.allclose(np.diff(vals), np.diff(vals)[0], rtol=0, atol=_EPS)):
        raise SchemaError("L1C optical QP needs ordered uniform whole native pixel footprints")
    return vals,name


def plan(context):
    if context.variable != "B2":
        return None
    source, = context.sources
    coarse = source.dataset
    field = coarse.get("B2")
    if field is None or field.attrs.get("physical_variable") != BLUE:
        return None
    target = context.parameters.get("target_grid")
    obs = context.observations
    clock = _epoch(coarse,field)
    mode,_ = official_s2_band_scale(field,"B2")
    alignment = coarse.attrs.get(ALIGN)
    if (mode != "toa_reflectance_fraction" or not isinstance(alignment,str) or not alignment.strip()
            or source.history or field.size > 4096 or field.attrs.get("spatial_semantics") != "cell_mean"
            or uses_unverified_centre_support(coarse,"B2")
            or coarse.attrs.get("source_role") not in {"measured","observation","original_measurement"}):
        raise SchemaError("L1C optical QP needs an identified native measured TOA blue area fraction, not a model centre or ground reflectance")
    if (not isinstance(target,xr.Dataset) or target.attrs.get("crs") != "EPSG:4326"
            or target.attrs.get(ALIGN) != alignment or not _identity(target)
            or _identity(target) == _identity(coarse) or _protected(target.attrs)
            or set(target.coords) != {"lat","lon"}):
        raise SchemaError("L1C optical QP needs distinct approved geometry for that registered acquisition")
    names, weight, pixels = {}, [], {}
    for axis in ("lat","lon"):
        if not np.array_equal(target[axis],getattr(context,"target_"+axis)):
            raise SchemaError("L1C optical QP requested axes differ from approved geometry")
        low,_ = _axis(coarse,axis)
        high,name = _axis(target,axis)
        if len(high) != 2*len(low)-1 or not np.allclose(high[::2],low,rtol=0,atol=_EPS):
            raise SchemaError("L1C optical QP needs exact whole 2x2 partition of each original coarse pixel")
        # Snap validated floating edge representation only; output retains actual target edges.
        hi=high.copy(); hi[::2]=low
        op=overlap_weights(hi,low,latitude=axis=="lat")
        if np.any(np.diff(op.indptr)!=2):
            raise SchemaError("L1C optical QP verified incomplete coarse-pixel support")
        names[axis]=name
        weight.append(op)
        pixels[axis]=high
    if set(target.data_vars)!=set(names.values()) or len(set(names.values()))!=2:
        raise SchemaError("L1C optical QP approved grid is geometry only")
    if not isinstance(obs,pd.DataFrame):
        raise SchemaError("L1C optical QP needs independent original compatible optical-pixel observations, not ground stations")
    meta=obs.attrs
    reference=meta.get("source_id")
    reference=reference.strip().casefold() if isinstance(reference,str) else ""
    cols={"station_id","time","latitude","longitude","variable","unit","value","split","qc_flag",
          "latitude_lower","latitude_upper","longitude_lower","longitude_upper"}
    if (not cols<=set(obs) or len(obs)<4 or len(obs)>target.sizes["lat"]*target.sizes["lon"]
            or not reference or reference in {"nan","none","unknown",_identity(coarse),_identity(target)}
            or _protected(meta) or meta.get("source_role")!="measured" or meta.get("crs")!="EPSG:4326"
            or meta.get(ALIGN)!=alignment or meta.get("measurement_support")!=SUPPORT
            or meta.get("temporal_semantics")!="instantaneous"
            or str(meta.get("timezone",meta.get("time_basis",""))).casefold()!="utc"
            or any(str(meta.get(key,"UTC")).casefold()!="utc" for key in ("timezone","time_basis"))
            or ({"interval_start","interval_end"}&set(obs))
            or not obs.qc_flag.eq("VALID").all() or not obs.split.eq("train").all()
            or not obs.variable.eq(BLUE).all() or not obs.unit.eq("1").all()
            or obs.station_id.isna().any() or not obs.station_id.is_unique
            or obs[["latitude","longitude"]].duplicated().any()
            or not pd.api.types.is_datetime64_any_dtype(obs.time.dtype)
            or not np.all(pd.to_datetime(obs.time,utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")==clock)):
        raise SchemaError("L1C optical QP needs independent measured train-only TOA pixels at the same true UTC; no ground or protected values")
    for name in ("radiometry_collection","processing_level","radiometry_representation","toa_dn_scale","toa_dn_offset"):
        if meta.get(name)!=field.attrs.get(name):
            raise SchemaError("L1C optical QP reference pixels must match measured harmonized spectral calibration")
    v=obs.value.to_numpy(dtype=float)
    if not np.isfinite(v).all() or np.any((v<0)|(v>1)):
        raise SchemaError("L1C optical QP native reference pixels are not finite valid TOA fractions")
    # Constraints index actual complete target pixels, not nearest stations.
    for axis,key in (("lat","latitude"),("lon","longitude")):
        borders=pixels[axis]
        yy=obs[key].to_numpy(dtype=float)
        ix=np.abs(target[axis].values[:,None]-yy).argmin(axis=0)
        if (not np.array_equal(yy,target[axis].values[ix])
                or not np.array_equal(obs[key+"_lower"],borders[ix])
                or not np.array_equal(obs[key+"_upper"],borders[ix+1])):
            raise SchemaError("L1C optical QP needs identified complete original reference-pixel footprints on the exact approved areas")
    return (sparse.kron(*weight,format="csr"),target,names), reference


def live_rgb(context):
    """Use only the actual scoped QP blue child and untouched registered green/red."""
    narrowed = [(i,b) for i,b in enumerate(context.sources) if "B2" in b.dataset
                and ((b.history and b.history[-1].method in _METHODS)
                     or b.dataset.attrs.get("processing_stage")=="constrained_downscaled")]
    if not narrowed:
        return None
    message="Galileo QP blue requires live verified spherical L1C TOA blue, independent exact-footprint B3/B4 and matching UTC"
    if len(narrowed)!=1 or len(context.sources)!=2 or context.auxiliaries:
        raise SchemaError(message)
    i, blue = narrowed[0]
    peer=context.sources[1-i]
    a,b=blue.dataset,peer.dataset
    if (not blue.history or blue.history[-1].method not in _METHODS or peer.history
            or not {"B3","B4"}<=set(b) or "B2" in b or a.attrs.get("coarse_consistency_operator")!=OPERATOR
            or a.attrs.get("source_role")!="model_estimate" or a.B2.attrs.get("spatial_semantics")!="cell_mean"
            or b.attrs.get("source_role") not in {"measured","observation","original_measurement"}):
        raise SchemaError(message)
    clock=_epoch(a,a.B2)
    cert=blue.history[-1].parameters.get(RECEIPT)
    if (not isinstance(cert,dict) or cert.get("alignment")!=a.attrs.get(ALIGN)
            or not a.attrs.get(ALIGN) or a.attrs.get(ALIGN)!=b.attrs.get(ALIGN)
            or cert.get("native_blue")!=_identity(a) or not _identity(b)
            or _identity(b) in {_identity(a),cert.get("reference_pixels"),cert.get("geometry")}
            or cert.get("utc")!=str(clock)):
        raise SchemaError(message)
    for band in ("B2","B3","B4"):
        ds=a if band=="B2" else b
        if _epoch(ds,ds[band])!=clock or ds[band].attrs.get("spatial_semantics")!="cell_mean":
            raise SchemaError(message)
        official_s2_band_scale(ds[band],band)
    for axis in ("lat","lon"):
        left,_=_axis(a,axis)
        right,_=_axis(b,axis)
        if not np.array_equal(a[axis],b[axis]) or not np.array_equal(left,right):
            raise SchemaError(message)
    for k in ("B3","B4"):
        if uses_unverified_centre_support(b,k):
            raise SchemaError(message)
    from pyproj import Geod

    month=int(pd.Timestamp(clock).month)-1
    if context.parameters.get("month",month)!=month:
        raise SchemaError("Galileo QP blue declared model month differs from the actual original UTC")
    spacing=context.parameters.get("input_resolution_m",30)
    if type(spacing) is not int or spacing<1:
        raise SchemaError("Galileo QP blue needs the declared native optical pixel size in metres")
    y,x=map(lambda ax:np.asarray(a[ax],dtype=float),("lat","lon"))
    geod=Geod(ellps="WGS84")
    lat_m=geod.inv(x[0],y[0],x[0],y[1])[2]
    lon_m=np.array([geod.inv(x[0],yi,x[1],yi)[2] for yi in y])
    if not np.allclose(np.r_[lat_m,lon_m],spacing,rtol=.02,atol=0):
        raise SchemaError("Galileo QP blue model pixel size does not match the native physical optical lattice")
    rgb=a[["B2"]].copy(deep=False)
    # Proven exact numeric grid, UTC and support; retain A's labelled axes.
    for band in ("B3","B4"):
        rgb[band]=b[band].variable
    return rgb, clock

def optical_receipt(context,result,report):
    """Attach only an actually solved, independently supported optical QP receipt."""
    if (context.variable!="B2" or result.data.dataset.B2.attrs.get("physical_variable")!=BLUE):
        return
    group = plan(context)
    ds=result.data.dataset
    if group is None or ds.attrs.get("coarse_consistency_operator")!=OPERATOR:
        raise SchemaError("L1C optical QP must enforce the actual original area equality")
    _,reference=group
    original=context.sources[0].dataset
    cert=dict(alignment=original.attrs[ALIGN],utc=str(_epoch(original,original.B2)),native_blue=_identity(original),
              geometry=_identity(context.parameters["target_grid"]),reference_pixels=reference)
    result.data.history[-1].parameters[RECEIPT]=cert
    report[RECEIPT]=True
