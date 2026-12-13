"""Automatic raw source binding for two separately defined station fits."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.gp_observation_interpolation_parent import PARENTS, RESOURCE
from ecodata.algorithms.station_rf_edk_epoch import A as RF_BACKGROUND, RESOURCE as EDK_RESOURCE
from ecodata.algorithms.station_rf_pchip_background import CRESSMAN, IDW, REGRESSION, RESOURCE as RF_RESOURCE


RF_AFFINE_RESOURCE="calibration_observations"

def direct(graph):
    steps=graph.get("nodes", ())
    if len(steps)!=2:
        return None
    a,b=steps
    if (a.get("algorithm") in PARENTS and b.get("algorithm")=="fusion.gp_residual"
            and len(a["parents"])==1 and a["parents"][0].startswith("source:")
            and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
        return a,b
    return None


def scoped_route(graph):
    """Return the actual reviewed two-fit nodes and precisely used side roles."""
    if gp := direct(graph):
        a,b=gp
        roles=("observations", RESOURCE)
        return a,b,roles+("auxiliary",) if a["algorithm"]=="station.pykrige_regression" else roles
    steps=graph.get("nodes", ())
    if len(steps)==2:
        a,b=steps
        if (a.get("algorithm")==REGRESSION and b.get("algorithm")=="bias.station_affine"
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
            return a,b,("observations",RF_AFFINE_RESOURCE,"auxiliary")
        if (a.get("algorithm")==RF_BACKGROUND and b.get("algorithm")=="fusion.kriging_edk"
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
            return a,b,("observations",EDK_RESOURCE,"auxiliary")
        if (a.get("algorithm")==RF_BACKGROUND and b.get("algorithm")=="bias.station_affine"
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
            return a,b,("observations",RF_AFFINE_RESOURCE,"auxiliary")
        if (a.get("algorithm")=="fusion.kriging_edk" and b.get("algorithm")=="bias.station_affine"
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
            return a,b,("observations",RF_AFFINE_RESOURCE)
        if (a.get("algorithm") in {IDW,CRESSMAN,REGRESSION} and b.get("algorithm")==RF_BACKGROUND
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph.get("output")==b["id"]):
            ports=("observations",RF_RESOURCE)
            return a,b,ports+("auxiliary",) if a["algorithm"]==REGRESSION else ports
    return None


def auto_bind(graph,sources,resources):
    from .workflow_auto_ports import _linked, _variable_matches
    from ecodata.algorithms.workflow_station_ports import MEASURED

    route=scoped_route(graph)
    if route is None:
        if RESOURCE in resources:
            raise ValueError("Independent GP observations need the reviewed direct station-fit to GP pair")
        if EDK_RESOURCE in resources:
            raise ValueError("Independent EDK observations need the reviewed direct background RF-to-EDK pair")
        if RF_RESOURCE in resources:
            raise ValueError("Independent background RF observations need the reviewed direct IDW, Cressman or terrain regression-to-background RF pair")
        return ()
    a,b,roles=route
    independent=roles[1]
    root=next((s for s in sources if s["id"]==a["parents"][0]),None)
    if not root:
        return ()
    picked=[]
    if "auxiliary" in resources and "auxiliary" not in roles:
        raise ValueError("此独立站测路径不使用上游地形；不能将其他辅助字段作为输入")
    for role in roles:
        options=[s for s in sources if s["id"]!=root["id"]
                 and s.get("resource_role")==role and not s.get("protected") and not s.get("training_view")
                 and _linked(s,(root,)) and _variable_matches(s,(root,))
                 and (role=="auxiliary" or str(s.get("role","")).strip().casefold() in MEASURED)]
        explicit=resources.get(role)
        if len(options)!=1 or (explicit and options[0]["field_id"]!=explicit):
            raise ValueError(f"未找到唯一并明确关联当前数据的 {role}；不猜测两套站测的拟合或订正用途")
        candidate,=options
        resources[role]=candidate["field_id"]
        picked.append(candidate)
    members=[s.get("member_token") for s in (root,*picked)]
    if not all(members) or len(members)!=len(set(members)):
        raise ValueError("原网格、上游实测、下游独立实测与辅助变量必须来自不同原始文件")
    return tuple(dict(node=a["id"] if role!=independent else b["id"],role=role,field=resource["field_id"])
                 for role,resource in zip(roles,picked))


def checked_bindings(context, scan, selected, stack, primary, variable, *, full, sample_window, sample_phase, terrain_affine=False):
    from pyproj import CRS
    from ecodata.io.structures import table_frame
    from .workflow_inputs import _workflow_measured_parent, _resource_field
    from .workflow_resources import reject_protected

    if sample_phase=="acceptance" or sample_window is not None:
        raise ValueError("独立站测拟合不能读取冻结验收分区；当前路径仅支持独立的真实单时刻站测")
    if not _same_utc_surface(primary,variable):
        raise ValueError("独立站测拟合需要一个有确切 UTC 的原二维格网")
    for_edk=EDK_RESOURCE in selected
    for_affine=RF_AFFINE_RESOURCE in selected
    for_rf=RF_RESOURCE in selected
    independent=EDK_RESOURCE if for_edk else RF_AFFINE_RESOURCE if for_affine else RF_RESOURCE if for_rf else RESOURCE
    files={}
    for role,item in selected.items():
        if (item.get("protected") or item.get("training_view")
                or item.get("ecodata_resource_for")!=primary.attrs.get("source_id")
                or item.get("resource_role")!=role or item.get("ecodata_resource_variable")!=variable):
            raise ValueError("独立拟合资料与真实原网格的角色、字段或分区不符")
        if role=="auxiliary":
            if for_edk or (for_affine and not terrain_affine):
                ds=_checked_rf_covariate(scan,item,stack,primary,variable)
            else:
                ds=_resource_field(scan,item,role,stack,full,list(selected.values()))
                reject_protected(ds)
        else:
            _,_,ds=_workflow_measured_parent(scan,{**item,"resource_role":"observations"},
                stack,full=full,sample_window=None,sample_phase=None,strict_train=True,
                exact_measured_role=role if for_edk or for_rf or for_affine else None)
            if not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True):
                raise ValueError("此独立站测路径需要原始 WGS84 站点")
            ds.attrs["crs"]="EPSG:4326"
        files[role]=ds
    ob=table_frame(files["observations"])
    ob.attrs.update(files["observations"].attrs)
    if context.target_lat is None and context.target_lon is None and "target_grid" not in context.parameters:
        context=replace(context,target_lat=tuple(primary.lat.values),target_lon=tuple(primary.lon.values))
    peer=files[independent]
    if for_rf:
        measured=table_frame(peer)
        measured.attrs.update(peer.attrs)
        peer=measured
    params={**context.parameters,independent:peer,"observation_crs":"EPSG:4326"}
    if for_edk or (for_affine and not terrain_affine and "auxiliary" in selected):
        # A consumes the checked named co-variate only. B will use only A's
        # live values as drift and its own independent measured response.
        if (not np.array_equal(primary.lat.values, context.target_lat)
                or not np.array_equal(primary.lon.values, context.target_lon)):
            raise ValueError("RF 独立站网自动绑定仅在原网格实际同坐标上试跑")
        name,=files["auxiliary"].data_vars
        prior=params.get("feature_groups")
        if prior is not None and (not isinstance(prior,dict) or prior.get("background") != [name]):
            raise ValueError("RF 背景特征与唯一核验的辅助字段不符")
        params["feature_groups"]={"background":[name]}
    return replace(context,observations=ob,auxiliaries=(files["auxiliary"],) if "auxiliary" in files else (),
                   parameters=params)


def _same_utc_surface(ds,v):
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared
    f=ds.get(v)
    return bool(f is not None and f.dims==("lat","lon") and "time" in f.coords and not f.time.ndim
           and f.time.dtype.kind=="M" and not np.isnat(f.time.values) and _utc_declared(ds,f)
           and f.attrs.get("temporal_semantics")=="instantaneous" and not f.time.attrs.get("bounds")
           and not f.time.encoding.get("bounds") and "time_bounds" not in ds)



def _checked_rf_covariate(scan,item,stack,primary,variable):
    from ecodata.algorithms.native_nearest_edk import _protected, _PROTECTED, _ROLE_LABELS
    from .sampling_plan import member_available
    from .workflow_inputs import _field, local_member
    from .workflow_resources import reject_protected

    row, field=_field(scan,item)
    if (row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"}
            or ((row["ref"][1] or row.get("containers")) and not member_available(row))):
        raise ValueError("RF 自动配对需要可核验的原始 NetCDF 背景辅助字段")
    raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    name=field["name"]
    data=raw[name]
    reject_protected(raw[[name]])
    origins={"simulation","forecast","model_estimate"}
    if (raw.attrs.get("ecodata_resource_role")!="auxiliary"
            or raw.attrs.get("ecodata_resource_for")!=primary.attrs.get("source_id")
            or raw.attrs.get("ecodata_resource_variable")!=variable
            or raw.attrs.get("source_role") not in origins
            or raw.attrs.get("ecodata_resource_provenance") not in origins
            or (data.attrs.get("source_role") is not None and data.attrs.get("source_role") not in origins)
            or not _same_utc_surface(raw,name) or raw.time.values!=primary.time.values
            or set(data.coords)!={"lat","lon","time"} or data.size>4096
            or raw.attrs.get("crs")!="EPSG:4326" or _protected(raw.attrs,data.attrs)
            or any(raw[k].ndim or str(raw[k].item()).strip().casefold() in _PROTECTED
                   for k in _ROLE_LABELS if k in raw and k!=name)
            or data.attrs.get("units")!=primary[variable].attrs.get("units")
            or not data.attrs.get("physical_variable")
            or data.attrs.get("physical_variable")!=primary[variable].attrs.get("physical_variable")
            or data.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or not np.array_equal(raw.lat.values,primary.lat.values)
            or not np.array_equal(raw.lon.values,primary.lon.values)
            or not np.isfinite(data.values).all()):
        raise ValueError("RF 背景辅助资料必须为同物理量、单位、原坐标与实际 UTC 的原模型估计；不能用验收资料")
    return raw[[name]]
