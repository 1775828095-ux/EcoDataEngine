"""Live forest predictions can seed QP but can never be coarse constraints."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .native_nearest_edk import _identity, _protected
from .station_rf_edk_epoch import DIRECT, RESOURCE, FIT, _fingerprint, scope
from .station_rf_native_roles import A as WEATHER, JOINT, _is_surface
from .workflow_station_ports import MEASURED

EDK="fusion.kriging_edk"
NATURAL="station.metpy_natural_neighbor"
PARENTS={WEATHER,JOINT,EDK,NATURAL}
KEY="_executor_live_forest_prior_before_qp"
B_STATIONS="qp_independent_station_observations"


def bind(context):
    from .universal3d_area_qp import KEY as UNIVERSAL_QP, bind as bind_universal

    if context.parameters.get(UNIVERSAL_QP) is not None:
        return bind_universal(context,B_STATIONS)
    from .qp_hourly_nearest_prior import KEY as HOURLY_QP, bind as bind_hourly

    if context.parameters.get(HOURLY_QP) is not None:
        return bind_hourly(context,B_STATIONS)
    from .qp_nearest_center_prior import KEY as EXACT_NEAREST, bind as bind_nearest

    if context.parameters.get(EXACT_NEAREST) is not None:
        return bind_nearest(context,B_STATIONS)
    producer=context.parameters.get(KEY)
    if producer == NATURAL:
        from .qp_measured_metpy_prior import bind

        return bind(context,B_STATIONS)
    if producer == EDK:
        from .qp_edk_prior import bind

        return bind(context,B_STATIONS)
    if producer not in PARENTS:
        if B_STATIONS in context.parameters:
            raise SchemaError("QP independent station resources need a verified live model initial field in this registered graph")
        return context,None,None
    source,=context.sources
    d=source.dataset
    f=d[context.variable]
    v=context.variable
    p=context.parameters
    measured=p.get(B_STATIONS)
    # The disjoint-epoch station check expects centre geometry only. The
    # true target bounds are checked below by the area-specific validator.
    centre_scope={k:value for k,value in p.items() if k!="target_grid"}
    scoped,_=scope(replace(context,parameters={**centre_scope,DIRECT:True,RESOURCE:measured}),
                   label="Forest-initialized same-UTC QP",producer=producer)
    a=p.get("coarse_reference")
    coarse=a.get(v) if isinstance(a,xr.Dataset) else None
    prior_fit=source.history[-1].parameters[FIT]
    fids={_fingerprint(d),prior_fit["source_fingerprint"],prior_fit["covariate_fingerprint"],_fingerprint(measured)}
    if (coarse is None or not _is_surface(a,coarse) or _protected(a.attrs,coarse.attrs)
            or not _fingerprint(a) or _fingerprint(a) in fids
            or a.attrs.get("crs")!="EPSG:4326" or a.attrs.get("source_role") not in MEASURED
            or coarse.attrs.get("source_role",a.attrs.get("source_role")) not in MEASURED
            or coarse.attrs.get("spatial_semantics")!="cell_mean" or coarse.time.values!=f.time.values
            or coarse.attrs.get("data_kind")!="continuous"
            or any(not f.attrs.get(k) or coarse.attrs.get(k)!=f.attrs[k] for k in ("units","physical_variable"))
            or not np.isfinite(coarse).all() or (coarse<0).any()):
        raise SchemaError("QP needs distinct original same-UTC measured coarse areas, never the RF grid-centre values")
    if (not np.isfinite(f).all() or f.size>4096 or (f<0).any()
            or any(wanted is None or not np.array_equal(f[axis],wanted) for axis,wanted in
                   (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("QP requires the actual finite live forest on the approved fine-cell centres with no extrapolation")
    anchor=a.expand_dims("time",axis=0)
    for axis in ("lat","lon"):
        name=a[axis].attrs.get("bounds") or a[axis].encoding.get("bounds")
        if not name or name not in a:
            raise SchemaError("QP measured coarse geography must include its actual native cell bounds")
        anchor[name]=a[name].variable
    # It is the detached, separately identified raw measurement that owns
    # equality constraints. The model history is kept on the result only.
    fresh=replace(scoped,sources=(EcoDataBundle(anchor),),
                  parameters={k:value for k,value in p.items() if k not in {AREA_PLAN,KEY,B_STATIONS}})
    identities={_identity(k) for k in (d,a,measured,context.auxiliaries[0],context.observations)}
    if None in identities or "" in identities or len(identities)!=5:
        raise SchemaError("QP needs all original source roles independent")
    plan=verified_area(fresh,identities-{_identity(measured)},raw=True)
    ready=replace(fresh,sources=(EcoDataBundle(anchor,source.history),),
                  parameters={**fresh.parameters,AREA_PLAN:plan})
    return ready,f,dict(actual_RF_used_only_as_soft_QP_prior=producer,
                        actual_coarse_area_from_independent_measured_source=True,
                        actual_independent_ground_station_count=len(scoped.observations),prior_native_UTC=str(f.time.values))
