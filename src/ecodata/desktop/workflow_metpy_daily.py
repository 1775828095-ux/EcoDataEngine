"""Bind original station predictors and optional prior only in an exact audited graph."""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.native_metpy_daily import EARLIER,PAIRS,QDM,STATS,RASTER,FIT_METHODS,DYNAMIC
from .workflow_train010 import hourly_shape
from ecodata.algorithms.native_cressman_calendar import B as CALENDAR,BRIDGE,PCHIP
from ecodata.algorithms.workflow_station_ports import MEASURED


def pair(graph):
    if (h:=hourly_shape(graph)) is not None:
        return h[0],h[1]
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if ((a["algorithm"],b["algorithm"]) in PAIRS and not a["parameters"]
            and len(a["parents"])==1 and b["parents"]==[a["id"]] and graph["output"]==b["id"]):
        return a,b


def eqm_ordinary(graph):
    from ecodata.algorithms.metpy_measured_residual import EQM,ORDINARY

    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if (a["algorithm"]==EQM and b["algorithm"]==ORDINARY and len(a["parents"])==1
                and b["parents"]==[a["id"]] and graph["output"]==b["id"]):
            return a,b


def bind(graph,sources,resources,linked,variable_matches):
    hit=pair(graph)
    eqm=eqm_ordinary(graph) if hit is None else None
    hit=hit or eqm
    if hit is None:
        return ()
    from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE,ORDINARY_TARGET
    a,b=hit
    root=next((x for x in sources if x["id"]==a["parents"][0]),None)
    if root is None:
        return ()
    mode=b["algorithm"]
    if eqm is None:
        roles={"target_grid":{"geometry"}} if a["algorithm"]==PCHIP else {"observations":MEASURED,"target_grid":{"geometry"}}
    else:
        roles={ORDINARY_RESOURCE:MEASURED,ORDINARY_TARGET:{"geometry"},
               "historical_simulation":{"simulation","forecast","model","model_estimate"},
               "training_reference":MEASURED}
    if mode==CALENDAR:
        roles["training_reference"]=MEASURED
    if mode in FIT_METHODS:
        if b["parameters"].get("replay_training_prefix") is False or "fitted_state" in resources:
            raise ValueError("This Linear QDM cannot skip actual separate earlier measured station replay")
        roles.update({EARLIER:MEASURED,"historical_simulation":{"simulation","forecast","model","model_estimate"},
                      "training_reference":MEASURED})
    result={};hints=[]
    for role,origins in roles.items():
        choices=[x for x in sources if x["id"]!=root["id"] and x.get("resource_role")==role and not x.get("protected")
                 and not x.get("training_view")
                 and linked(x,(root,)) and variable_matches(x,(root,))
                 and (x.get("ecodata_resource_provenance") or x.get("role")) in origins]
        if len(choices)>1:
            raise ValueError(f"More than one verified {role} matches the native MetPy original; no guess")
        if not choices:
            if role in resources:
                raise ValueError(f"Native MetPy resource {role} lacks original physical linkage")
            return ()
        choice,=choices
        field=choice["field_id"]
        if resources.get(role,field)!=field:
            raise ValueError(f"Native MetPy {role} differs from the uniquely linked data")
        result[role]=field
        if role not in resources:
            hints.append(dict(node=(b["id"] if role in {"training_reference","historical_simulation",EARLIER,ORDINARY_RESOURCE,ORDINARY_TARGET}
                                   else a["id"]),role=role,field=field))
    if len(set(result.values()))!=len(result):
        raise ValueError("The native MetPy roles must not reuse one field")
    if mode in FIT_METHODS and mode!=DYNAMIC:
        b["parameters"]={**b["parameters"],"replay_training_prefix":True}
    if mode==CALENDAR and (h:=hourly_shape(graph)) is not None and h[2] is None:
        step="auto_native_cressman_site"
        names={x["id"] for x in (*graph["nodes"],*sources)}
        while step in names:step+="_site"
        graph["nodes"].insert(graph["nodes"].index(b),dict(id=step,algorithm=BRIDGE,parents=[a["id"]],
                                                            parameters={"series_kind":"hourly"}))
        b["parents"]=[step]
        hints.append(dict(node=step,role="earlier_measured_verified_station_target",field=result["training_reference"]))
    resources.update(result)
    return hints


def station_network(scan,bindings,fid,role,primary,variable,stack,*,select_dates):
    from .workflow_inputs import _field
    from .scan import local_member
    from ecodata.io.structures import table_frame
    from ecodata.algorithms.native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS

    chosen=next((x for x in bindings if x["field_id"]==fid),None)
    if chosen is None or chosen.get("training_view") or chosen.get("resource_role")!=role or chosen["variable"]!="value":
        raise ValueError(f"Native MetPy needs independently identified original station file ({role})")
    row,field=_field(scan,chosen)
    if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
        raise ValueError("Native MetPy uses bounded seekable original NetCDF station networks")
    raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    needed={"time","station_id","latitude","longitude","value","qc_flag","variable","unit","split"}
    actual=raw.get("value")
    if (actual is None or actual.ndim!=1 or not 5<=actual.size<=16_384 or not needed<=set(raw.variables)
            or not raw.attrs.get("row_dimension") or actual.dims!=(raw.attrs["row_dimension"],)
            or any(raw[k].dims!=actual.dims for k in needed)
            or raw.attrs.get("ecodata_resource_role")!=role
            or raw.attrs.get("ecodata_resource_for")!=primary.attrs.get("source_id")
            or raw.attrs.get("ecodata_resource_variable")!=variable
            or not _identity(raw) or _identity(raw)==_identity(primary)
            or _protected(raw.attrs,*[raw[k].attrs for k in needed])
            or {"z","pressure","height","elevation_unit","pressure_unit"}&set(raw.variables)):
        raise ValueError("Native MetPy station source is not the actual bounded original surface predictor file")
    for col in (set(_ROLE_LABELS)|{"split","protected","qc_flag"})&set(raw.variables):
        labels=raw[col]
        if labels.dims not in ((),actual.dims) or labels.size>16_384:
            raise ValueError("Native MetPy station labels have invalid shape")
        text=np.char.lower(np.char.strip(labels.values.astype(str)))
        if (np.isin(text,list(_PROTECTED)).any() or (col=="split" and not np.all(text=="train"))
                or (col=="protected" and np.isin(text,["1","true","yes"]).any())
                or (col=="qc_flag" and not np.all(text=="valid"))):
            raise ValueError("Native MetPy cannot use held/protected station rows or unresolved measured QC")
    shape={k for k in needed if k in raw.data_vars}
    for extra in {"source_role","temporal_semantics"}&set(raw.data_vars):
        if raw[extra].dims==actual.dims:
            shape.add(extra)
    raw=raw[sorted(shape)]
    if select_dates:
        when=raw.time
        if when.dtype.kind not in "MSUO":
            raise ValueError("Station predictor UTC cannot be inferred from numeric offsets")
        clock=pd.to_datetime(when.values,utc=True,errors="raise",format="mixed").tz_localize(None)
        picked=np.flatnonzero(np.isin(clock.values,np.atleast_1d(primary.time.values)))
        if not len(picked):
            raise ValueError("No original station observations cover this actual modeled UTC window")
        raw=raw.isel({actual.dims[0]:picked})
    table=table_frame(raw.load())
    table.attrs.update(raw.attrs)
    table.time=pd.to_datetime(table.time,utc=True,errors="raise",format="mixed").dt.tz_localize(None)
    return table


def earlier_eqm_grid(context,declared):
    """Distinct native earlier per-centre data, not a one-dimensional site prior."""
    from dataclasses import replace
    from ecodata.algorithms.prior_graph_replay import validate_replay_binding, _same_support, _clock

    roles=("historical_simulation","training_reference")
    if set(declared)!=set(roles) or len(context.sources)!=1 or context.validation_reference is not None:
        raise ValueError("One-epoch EQM Ordinary needs its two true earlier grid roles, not a supplied fit or validation")
    prior={r:declared[r][0] for r in roles}
    now=context.sources[0].dataset
    v=context.variable
    f=now[v]
    if (f.dims!=("time","lat","lon") or f.sizes["time"]!=1
            or now.attrs.get("crs")!="EPSG:4326" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in now):
        raise ValueError("Earlier EQM Ordinary needs a true instantaneous WGS84 centre grid at one actual application epoch")
    dates=[]
    inputs={}
    for role,ds in prior.items():
        validate_replay_binding(role,ds,now,v,_clock(f)[0])
        _same_support(now,ds,v)
        field=ds[v]
        if (field.dims!=f.dims or ds.attrs.get("crs")!="EPSG:4326"
                or "time_bounds" in ds or not np.isfinite(field).all()):
            raise ValueError("EQM training arrays must be true finite same-grid earlier centre samples, not areal or unbound sites")
        dates.append(_clock(field))
        inputs[role]=field.assign_attrs(split="train",source_id=ds.attrs["source_id"],source_role=ds.attrs["source_role"])
    if not dates[0].equals(dates[1]):
        raise ValueError("Earlier EQM model and independent measured centres must share the actual retained dates")
    return replace(context,parameters={**context.parameters,**inputs,"calibration_source_id":now.attrs["source_id"],
                   "resource_preparation":{r:declared[r][1] for r in roles}})
