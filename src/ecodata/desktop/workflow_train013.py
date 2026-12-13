"""Bind physically distinct original C13 sources only for exact supported given graphs."""
from ecodata.algorithms import native_calibrated_linear as calibrated
from ecodata.algorithms import barnes_verified_calendar_residual as monthly

MEASURED={"measured","observation","observations","station_observations"}
MODEL={"model","simulation","forecast","model_estimate"}


def shape(graph):
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if (len(a["parents"])!=1 or not a["parents"][0].startswith("source:") or
            b["parents"]!=[a["id"]] or b["id"]!=graph["output"]):
        return None
    if a["algorithm"] in calibrated.PRODUCERS and b["algorithm"]==calibrated.LINEAR:
        return a,b,"calibrated"
    p=a["parameters"]
    if (a["algorithm"]==monthly.A and b["algorithm"]==monthly.CRESSMAN
            and p.get("statistic")=="mean" and p.get("target_frequency")=="MS"
            and p.get("ape_complete_periods") is True):
        return a,b,"monthly"


def roles(mode):
    base={"target_grid":{"geometry"},"observations":MEASURED}
    if mode=="calibrated":
        base.update(training_reference=MEASURED,historical_simulation=MODEL)
    return base


def bind(graph,sources,bindings,resources,linked,matches):
    if (hit:=shape(graph)) is None:
        return []
    a,b,mode=hit
    root=bindings.get(a["parents"][0])
    if root is None:
        return []
    # Optional only when no relevant typed measured inputs were supplied;
    # the established diagnostic covers ordinary tool use outside this scope.
    if not any(s.get("resource_role")=="observations" and linked(s,(root,))
               and matches(s,(root,)) for s in sources if s["id"]!=root["id"]):
        return []
    picks={}
    for role,origins in roles(mode).items():
        matches_role=[q for q in sources if q["id"]!=root["id"] and q.get("resource_role")==role
                and not q.get("protected") and not q.get("training_view") and linked(q,(root,))
                and matches(q,(root,)) and (q.get("ecodata_resource_provenance") or q.get("role")) in origins]
        if len(matches_role)!=1 or (role in resources and resources[role]!=matches_role[0]["field_id"]):
            raise ValueError(f"Scoped C13 measured residual needs exactly one independently linked original {role}")
        picks[role]=matches_role[0]
    files={q.get("member_token") for q in (root,*picks.values())}
    if None in files or "" in files or len(files)!=1+len(picks):
        raise ValueError("C13 model, earlier resources, observed residuals and geometry must come from distinct original files")
    hints=[dict(node=(b if k in {"observations","target_grid"} else a)["id"],role=k,field=q["field_id"])
           for k,q in picks.items() if k not in resources]
    resources.update({k:q["field_id"] for k,q in picks.items()})
    return hints


def read_daily_measured(scan,bindings,fid,model,variable,stack):
    import xarray as xr
    from .scan import local_member
    from .workflow_inputs import _field
    from .workflow_resources import reject_protected
    from ecodata.io.structures import table_frame

    selection=next((q for q in bindings if q["field_id"]==fid),None)
    if (selection is None or selection.get("protected") or selection.get("training_view")
            or selection.get("resource_role")!="observations" or selection["variable"]!="value"):
        raise ValueError("Monthly Cressman needs actual independently linked daily measurement records")
    row,_=_field(scan,selection)
    if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
        raise ValueError("Monthly measured residual needs bounded original seekable NetCDF records")
    ds=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    cols={"station_id","latitude","longitude","value","time","time_end","qc_flag","split","variable","unit"}
    if (not cols<=set(ds.variables) or not 5*28<=ds.value.size<=36*31 or ds.value.ndim!=1
            or any(ds[k].dims!=ds.value.dims for k in cols)
            or ds.attrs.get("ecodata_resource_for")!=model.attrs.get("source_id")
            or ds.attrs.get("ecodata_resource_variable")!=variable
            or ds.attrs.get("ecodata_resource_role")!="observations"
            or ds.attrs.get("ecodata_resource_provenance") not in MEASURED):
        raise ValueError("Monthly Cressman requires actual measured daily UTC start/end with the approved original source linkage")
    reject_protected(ds)
    rows=table_frame(ds)
    rows.attrs.update(ds.attrs)
    return rows


def retain_calibration_history(context,declared):
    """No eager generic single-entity fit: A validates the exact physical grid."""
    from dataclasses import replace
    from ecodata.algorithms.prior_graph_replay import _clock,validate_replay_binding

    roles={"historical_simulation","training_reference"}
    if set(declared)!=roles or len(context.sources)!=1 or context.validation_reference is not None:
        raise ValueError("Scoped C13 calibration needs exactly two earlier originals; held data cannot be fitted")
    d=context.sources[0].dataset
    v=context.variable
    cut=_clock(d[v])[0]
    prior={}
    proof={}
    for role in sorted(roles):
        prior[role],proof[role]=declared[role]
        validate_replay_binding(role,prior[role],d,v,cut)
    return replace(context,parameters={**context.parameters,"prior_resources":prior,
             "prior_replay_application_start":str(cut),
             "resource_preparation":{**context.parameters.get("resource_preparation",{}),**proof}})
