"""Strict actual geometric support for reviewed single-station historical replay."""
import numpy as np
from pyproj import CRS, Transformer

WARP = "bridge.reproject_crs"
MEAN = "spatial.xarray_mean"
MEDIAN = "spatial.xarray_median"


def _original_forecast(dataset, variable):
    field = dataset[variable]
    if (dataset.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
            or field.attrs.get("spatial_semantics") != "grid_estimate"
            or field.attrs.get("data_kind") != "continuous"
            or any(field.attrs.get(k) for k in ("spatial_statistic","source_spatial_semantics","distribution_transform"))
            or dataset.attrs.get("station_interpolation_origin")):
        raise ValueError("Requires an original continuous forecast center field, not a footprint mean or interpolated stations")


def _spacing(ds, axis):
    x = np.asarray(ds[axis].values, float)
    if ds[axis].dims != (axis,) or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Spatial replay requires finite, regular, labeled coordinate centers")
    spacing = float(np.diff(x)[0])
    if not spacing>0 or not np.allclose(np.diff(x),spacing,rtol=0,atol=max(1e-10,spacing*1e-10)):
        raise ValueError("Spatial replay requires finite, regular, increasing coordinate centers")
    return x,spacing


def warp_geometry(raw, historical, context, variable):
    """Verify the actual approved projected-to-geographic nearest warp, not a label change."""
    from rasterio.warp import calculate_default_transform

    for dataset in (raw,historical):
        _original_forecast(dataset, variable)
        if (not dataset.attrs.get("crs") or not CRS.from_user_input(dataset.attrs["crs"]).equals(CRS.from_epsg(3857))
                or dataset[variable].dims != ("time","y","x")
                or any(dataset[axis].attrs.get("units") != "m" for axis in ("y","x"))):
            raise ValueError("Station affine warp requires actual EPSG:3857 model coordinates in metres")
    x,dx = _spacing(raw,"x")
    y,dy = _spacing(raw,"y")
    step = [event.parameters for event in context.sources[0].history if event.method == WARP]
    if (len(step)!=1 or step[0].get("skipped") or step[0].get("method")!="nearest"
            or step[0].get("from_crs")!="EPSG:3857" or step[0].get("to_crs")!="EPSG:4326"):
        raise ValueError("Station affine replay requires the real EPSG:3857-to-EPSG:4326 nearest warp receipt")
    t,w,h = calculate_default_transform("EPSG:3857","EPSG:4326",len(x),len(y),
                                           x[0]-dx/2,y[0]-dy/2,x[-1]+dx/2,y[-1]+dy/2)
    lat = (t.f+(np.arange(h)+.5)*t.e)[::-1]
    lon = t.c+(np.arange(w)+.5)*t.a
    target = context.parameters["verified_station_target"]
    ox,oy = Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True).transform(target["lon"],target["lat"])
    if not (x.min()<=ox<=x.max() and y.min()<=oy<=y.max()):
        raise ValueError("Station affine warp would extrapolate beyond the original projected forecast centers")
    return (lat,lon),dict(source_crs="EPSG:3857",crs="EPSG:4326",resampling="nearest",
                         true_crs_warp=True,no_extrapolation=True,output_shape=[h,w])


def mean_sample_windows(raw, historical, geometry, variable, pixel):
    """Require whole nested bins of genuine forecast center samples at the requested support."""
    _original_forecast(raw, variable)
    _original_forecast(historical, variable)
    windows = {}
    for axis,center in zip(("lat","lon"),pixel):
        fine,d = _spacing(raw,axis)
        coarse,D = _spacing(geometry,axis)
        width = int(round(D/d))
        boundaries = np.r_[coarse-D/2,coarse[-1]+D/2]
        source_edges = np.r_[fine-d/2,fine[-1]+d/2]
        if (width<2 or not np.isclose(D/d,width,rtol=0,atol=1e-8)
                or any(not np.isclose(v,source_edges,rtol=0,atol=1e-8).any() for v in boundaries)):
            raise ValueError("Station monthly means require complete nested bins of original forecast centers")
        idx = np.flatnonzero((fine>center-D/2) & (fine<center+D/2))
        if len(idx)!=width:
            raise ValueError("Actual selected monthly station cell has incomplete center samples")
        windows[axis] = idx
    return windows


def verify_sampled_mean(raw, station, variable, windows):
    expected = raw[variable].isel(**windows).mean(("lat","lon")).values
    if not np.allclose(expected, station[variable].values[:,0,0], rtol=0, atol=1e-9):
        raise ValueError("Actual station estimate differs from the arithmetic mean of its compared original model centers")



def verify_sampled_median(raw, station, variable, windows):
    expected = raw[variable].isel(**windows).median(("lat","lon"),skipna=False).values
    if not np.allclose(expected, station[variable].values[:,0,0], rtol=0, atol=1e-9):
        raise ValueError("Actual station estimate differs from the median of its compared original model centers")
