"""Additional scoped station backgrounds; no extra station claims."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED

UNITS="units.harmonize"
AREA="spatial.conservative"
AREA_ALIAS="spatial.regrid.conservative"
RESIDUAL="fusion.residual"
HOUR_NEAREST="baseline.temporal_nearest"
HOUR_LINEAR="baseline.temporal_linear"
from .c13_coarse_station_background import A as COARSE

STAY={UNITS,RESIDUAL,COARSE}


def transformed(context,o,f,original,rows,parent,peer):
    operation=parent["algorithm"]
    report=parent.get("report") or {}
    event=context.sources[0].history[-1] if context.sources[0].history else None
    if operation==UNITS:
        from ecodata.engines.units import UnitEngine

        old,new=o.attrs["units"],f.attrs["units"]
        if (not event or event.method!=UNITS or report.get("from_unit")!=old or report.get("to_unit")!=new
                or parent.get("verified_unit_conversion")!=new or old==new):
            raise SchemaError("Barnes needs actual unit conversion of A, not a unit label substitution")
        scale,offset=UnitEngine().affine(old,new)
        if scale==1. and offset==0.:
            raise SchemaError("Equivalent unit label alone is not an actual Barnes background transformation")
        return o.values*scale+offset
    if operation in {AREA,AREA_ALIAS}:
        from .metpy_centre_handoff import _area_operator
        from ecodata.spatial.regridding import uses_unverified_centre_support

        target=context.parameters.get("target_grid")
        if (not event or event.method!="spatial.regrid.conservative" or
                f.attrs.get("spatial_semantics")!="cell_mean" or
                o.attrs.get("cell_methods")!="area: mean" or uses_unverified_centre_support(original,o.name)
                or not isinstance(target,xr.Dataset) or target.attrs.get("crs")!="EPSG:4326" or
                not _identity(target) or _identity(target)==_identity(original)
                or _protected(target.attrs,*(v.attrs for v in target.variables.values()))
                or str(target.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                or str(target.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
                or any(not np.array_equal(target[a],f[a]) for a in ("lat","lon"))):
            raise SchemaError("Station inference needs A's genuine original conservative mean and its independently approved bounded target")
        for a in ("lat","lon"):
            name=target[a].attrs.get("bounds") or target[a].encoding.get("bounds")
            if not name or name not in target:
                raise SchemaError("Conservative station background needs explicit actual target bounds")
        y,x=_area_operator(original,target,o)
        return y@o.values@x.toarray().T
    if operation==RESIDUAL:
        from .metpy_measured_residual import _checked
        from .gp_pressure_parent import cohort_receipt
        from .gp_scoped_residual_parent import KEY
        from ecodata.fusion.residual import ResidualFieldFusion,ResidualFusionConfig
        from ecodata.core.schemas import EcoDataBundle

        c=_checked(peer)
        prior=cohort_receipt(replace(context,observations=c,
                       parameters={**context.parameters,"observation_crs":"EPSG:4326"}),c)
        latter=cohort_receipt(replace(context,observations=rows,
                       parameters={**context.parameters,"observation_crs":"EPSG:4326"}),rows)
        if (prior["source_fingerprint"]==latter["source_fingerprint"] or
                set(prior["station_keys"]) & set(latter["station_keys"])):
            raise SchemaError("Regression needs disjoint actual A and B raw measured cohorts, including distinct sites and IDs")
        if (not event or event.method!=RESIDUAL
                or report.get(KEY)!={**prior,"epoch":str(f.time.values)}
                or report.get("observation_count")!=len(c) or report.get("observation_epochs")!=1
                or report.get("measured_observation_parent_used") is not True
                or report.get("background_parent_used") is not True
                or report.get("actual_residual_interpolation")!="linear"
                or report.get("actual_residual_outside_hull") not in {"nan","mask"}
                or not pd.to_datetime(c.time).eq(pd.Timestamp(f.time.values)).all()
                or f.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}):
            raise SchemaError("Regression needs A's actual live checked measured residual before fitting a new independent observation set")
        out=ResidualFieldFusion(ResidualFusionConfig(o.name,"linear",report["actual_residual_outside_hull"])).apply(
              EcoDataBundle(original),EcoDataBundle(peer)).data.dataset
        actual=context.sources[0].dataset
        if any(k not in actual or not np.allclose(actual[k],out[k],atol=1e-9,rtol=0)
               for k in ("background_value","residual_correction")):
            raise SchemaError("Regression residual raster needs the real original background and its actual measured corrections")
        return out[o.name].values
    if operation==COARSE:
        from .c13_coarse_station_background import expected
        return expected(context,o,f,original,rows,parent)
    raise SchemaError("Unreviewed station drift predecessor")
