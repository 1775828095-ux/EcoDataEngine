"""A verified real Universal3D plane initializes QP, but never defines measured area."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset,table_frame
from .detail_qp_area import KEY as AREA_PLAN,verified_area
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
from .ordinary3d_measured_coarse_area import check
from .workflow_station_ports import checked_observation_parent

A="station.pykrige_universal3d"
B="downscale.qp"
KEY="_executor_actual_universal3d_soft_area_qp"


def bind(context,station_role):
    m,root=context.parameters[KEY]
    live=check(context,m,root,method=A)
    source,=live.sources
    plane=source.dataset[context.variable]
    station_a=context.observations
    raw=context.parameters.get(station_role)
    if isinstance(raw,pd.DataFrame):
        attrs=dict(raw.attrs)
        raw=table_dataset(raw,crs=attrs.get("crs")).assign_attrs(attrs)
    import xarray as xr

    if (not isinstance(raw,xr.Dataset) or not _identity(raw) or _protected(raw.attrs)
            or not "value" in raw or not 6<=raw.value.size<=128
            or raw.attrs.get("vertical_datum")!=plane.z.attrs["vertical_datum"]
            or raw.attrs.get("temporal_semantics")!="instantaneous"
            or _identity(raw) in {_identity(station_a),_identity(source.dataset),
                  _identity(context.parameters["coarse_reference"]),_identity(context.parameters["target_grid"])}
            or any(np.isin(np.char.lower(np.char.strip(raw[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in (*_ROLE_LABELS,"dataset_split","protected") if k in raw)):
        raise SchemaError("Universal3D QP needs independent unscored measured stations at the actual physical height and datum")
    from .station_level_plane import verify_calibration_height

    verify_calibration_height(raw,float(plane.z.values),purpose="Universal3D QP")
    checked=checked_observation_parent(raw,field_metadata={})
    from pyproj import CRS

    if not CRS.from_user_input(checked.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True):
        raise SchemaError("Universal3D QP stations must be on the same explicit WGS84 surface")
    rows=table_frame(checked)
    rows.attrs.update(raw.attrs,vertical_unit="m")
    if (len(rows)!=raw.value.size or not rows.station_id.is_unique or rows.duplicated(["latitude","longitude"]).any()
            or not np.all(rows.time.values==plane.time.values) or set(rows.variable)!={plane.attrs["physical_variable"]}
            or set(rows.unit)!={plane.attrs["units"]} or not rows.latitude.between(float(plane.lat[0]),float(plane.lat[-1])).all()
            or not rows.longitude.between(float(plane.lon[0]),float(plane.lon[-1])).all()
            or set(cohort_receipt(replace(context,parameters={**context.parameters,"observation_crs":"EPSG:4326"}),rows)["station_keys"])
               & set(source.history[-1].parameters["training_station_keys"])):
        raise SchemaError("Universal3D QP requires same-UTC physical units and original B station identities disjoint from A, inside the real target geometry")
    coarse=context.parameters["coarse_reference"]
    timed=coarse.expand_dims("time",axis=0)
    for axis in ("lat","lon"):
        n=coarse[axis].attrs.get("bounds") or coarse[axis].encoding.get("bounds")
        timed[n]=coarse[n].variable
    excluded={KEY,station_role,"qp_area_target_grid","_verified_live_centre_measured_area_plan",
              "_actual_raster_measured_coarse_prior"}
    clean={k:v for k,v in context.parameters.items() if k not in excluded}
    local=replace(context,sources=(EcoDataBundle(timed),),observations=rows,parameters=clean)
    operator=verified_area(local,{_identity(root.dataset),_identity(station_a)},raw=True)
    local=replace(local,sources=(EcoDataBundle(timed,source.history),),parameters={**clean,AREA_PLAN:operator})
    return local,plane,dict(actual_Universal3D_used_only_as_soft_QP_prior=True,separate_original_measured_coarse_areas=True,
                            independent_same_height_station_count=len(rows),actual_height_m=float(plane.z.values),
                            actual_vertical_datum=plane.z.attrs["vertical_datum"])
