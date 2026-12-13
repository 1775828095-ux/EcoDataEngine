"""Prove numerical model-centre methods without treating their results as instruments."""
import numpy as np
from ecodata.core.exceptions import SchemaError
from .station_live_drift import MEDIAN,NATIVE_CUBIC,RASTER_BILINEAR,RASTER_IDW,SAMPLE_MEAN
from .native_nearest_edk import _identity


def expected_values(context,o,f,original,parent):
    op=parent["algorithm"];report=parent.get("report") or {}
    bundle=context.sources[0];event=bundle.history[-1] if bundle.history else None
    if (o.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or original.attrs.get("spatial_semantics") in {"cell_mean","flux","cell_min","cell_max","cell_median"}
            or o.attrs.get("cell_methods") or o.attrs.get("recovery_mask")):
        raise SchemaError("Native station background needs original modeled centre values, not cell averages or earlier imputation")
    if op==SAMPLE_MEAN:
        if not event or event.method!=op or report.get("method")!="mean":
            raise SchemaError("Station background requires an actual native xarray Mean")
        cuts=[];widths=[]
        for axis in ("lat","lon"):
            src=o[axis].values;qs=f[axis].values
            d=src[1]-src[0];spacing=qs[1]-qs[0]
            ratio=int(round(spacing/d))
            lo=int(round((qs[0]-(ratio-1)*d/2-src[0])/d));hi=lo+ratio*len(qs)
            if (ratio<2 or lo<0 or hi>len(src) or not np.allclose(np.diff(src),d,atol=1e-10,rtol=0)
                    or not np.allclose(np.diff(qs),ratio*d,atol=1e-10,rtol=0)
                    or not np.allclose(src[lo:hi].reshape(-1,ratio).mean(1),qs,atol=1e-10,rtol=0)):
                raise SchemaError("Station sample Mean needs exact complete original centre bins, not trimmed or measured area")
            cuts.append(slice(lo,hi));widths.append(ratio)
        return o.values[tuple(cuts)].reshape(f.sizes["lat"],widths[0],f.sizes["lon"],widths[1]).mean((1,3))
    if op==MEDIAN:
        from scipy.ndimage import median_filter

        if (report.get("size")!=3 or report.get("boundary")!="reflect" or report.get("training") is not False
                or report.get("actual_verified_native_spatial_rf_predictor")!={"producer":op,
                  "actual_utc":str(f.time.values),"native_modeled_source":_identity(original),
                  "sample_statistic":"local_median","actual_observed_area":False}
                or report.get("selected_height_m") is not None):
            raise SchemaError("Station drift needs actual surface 3x3 Median, not a level, lattice feature or unchanged estimate")
        z=median_filter(o.values,size=3,mode="reflect")
        if np.array_equal(z,o.values):
            raise SchemaError("Unchanged Median cannot certify a new numeric station drift")
        return z
    if op==NATIVE_CUBIC:
        if not event or event.method!=op or report.get("method")!="cubic":
            raise SchemaError("Station residual needs actually executed native xarray Cubic")
        return o.interp(lat=f.lat,lon=f.lon,method="cubic").values
    if op==RASTER_BILINEAR:
        if report.get("upstream")!="spatial.bilinear":
            raise SchemaError("Station residual needs actually executed raster Bilinear")
        return o.interp(lat=f.lat,lon=f.lon,method="linear").values
    if op==RASTER_IDW:
        from ecodata.fusion.point_weights import distance_weights

        if (report.get("upstream")!="fusion.idw" or report.get("support_approximation")!=
                "upstream raster values as centre-value proxies; not true point observations"
                or report.get("selected_pressure") is not None or report.get("selected_height_m") is not None
                or o.size*f.size>2_000_000 or report.get("boundary_extended_pixels")!=0):
            raise SchemaError("Station residual needs actual bounded centre-model IDW without a pressure or instrument substitution")
        u=lambda p:np.column_stack([x.ravel() for x in np.meshgrid(p.lon.values,p.lat.values)])
        w=distance_weights(u(o),u(f),2.)
        return ((w@o.values.ravel())/w.sum(axis=1)).reshape(f.shape)
    raise SchemaError("Unreviewed station centre-background producer")
