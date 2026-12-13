"""Actual ordinary desktop workflow with unique original resources, no injected bindings."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph
from test_remediation006_station_checks import (
    AFFINE,I,I_END,MEAN,MID,NAT,NEAR,O,VAR,mean_pair,metpy_scene,record,shape,
)

PAIRS={"06-010":(NAT,O),"06-040":(MEAN,AFFINE),"06-065":(NEAR,I),"06-085":(O,I)}


@pytest.mark.parametrize("rid",PAIRS)
def test_verified_regular_desktop_selects_scoped_resources_and_reads_back(tmp_path,rid):
    a,b=PAIRS[rid];phase=0
    if a==NAT:
        _,raw,obs,_,mid,g,_=metpy_scene(phase)
        raw.attrs["source_role"]="simulation";raw[VAR].attrs["source_role"]="simulation"
        geoms={MID:mid,"target_grid":g}
        measures="observations"
    elif a==MEAN:
        _,raw,obs,g,_,_=mean_pair(phase,"scalar")
        geoms={"target_grid":g}
        measures="calibration_observations"
    else:
        raw,mid,g=shape("spatial.regrid.nearest",phase)
        geoms={"target_grid":mid,I_END:g}
        measures=None
    if a!=MEAN:
        for axis in ("lat","lon"):
            k=raw[axis].values;dx=k[-1]-k[-2]
            raw=raw.reindex({axis:np.r_[k,k[-1]+dx,k[-1]+2*dx]},method="nearest")
    answers=[]
    flavors=("original","modify A","alter geometry carriers","modify only B") if a==MEAN else (
        "original","modify A","alter geometry carriers")
    for flavor in flavors:
        folder=tmp_path/flavor;folder.mkdir()
        field=raw.copy(deep=True)
        if flavor=="modify A" and a!=NAT:field[VAR].values[2:6,2:6]+=1.19
        if flavor=="alter geometry carriers" and a==NAT:field[VAR].values[:]+=8.2
        field.to_netcdf(folder/"raw.nc")
        for role,src in geoms.items():
            t=src.copy(deep=True).assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
               ecodata_resource_variable=VAR,ecodata_resource_for=raw.attrs["source_id"],split="development")
            t["carrier"]=(("lat","lon"),np.full((t.lat.size,t.lon.size),2.2 if flavor=="alter geometry carriers" else 1.4),
                          dict(units="1"))
            t.to_netcdf(folder/(role+".nc"))
        if measures:
            o=obs.copy(deep=True)
            if a==NAT and flavor=="modify A":o.loc[7:15,"value"]+=1.19
            if a==MEAN and flavor=="modify only B":o.loc[2:5,"value"]+=.81
            if o.time.dtype.kind=="M":o.time=o.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            w=table_dataset(o,crs="EPSG:4326").assign_attrs({**obs.attrs,"ecodata_resource_role":measures,
                     "ecodata_resource_provenance":"measured","ecodata_resource_variable":VAR,
                     "ecodata_resource_for":raw.attrs["source_id"],"split":"development"})
            w.to_netcdf(folder/(measures+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};approved={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="raw.nc" else "value" if row["name"]==str(measures)+".nc" else "carrier"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==name:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]={"variable_name":name}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["raw.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,protocol,approved)
        G=graph(("A",a,[ids["raw.nc"]],{}),("B",b,["A"],{}))
        proposal=field_workflow_option({"graph":G},{"id":f"c006-{rid}-actual-scope","field_workflow_protocol":protocol})
        roles=set(geoms)|({measures} if measures else set())
        assert proposal["resource_bindings"]=={role:ids[role+".nc"] for role in roles}
        assert {p["role"] for p in proposal["automatic_connections"]}==roles
        if flavor=="original":
            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation|not locked acceptance|正式验收"):
                bind_workflow_inputs(scan,proposal["field_bindings"],proposal["graph"],stack,
                    resources=proposal["resource_bindings"],registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[proposal]);assert proposal["field_trial_passed"],proposal["field_trials"]
        result=selected_result(scan,proposal)
        receipt,=result["original_report"]
        assert receipt["output_read_back"] and [s["algorithm"] for s in receipt["executed_graph"]["nodes"]]==[a,b]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as saved:
            for ax in ("lat","lon"):np.testing.assert_array_equal(saved[ax],g[ax])
            np.testing.assert_array_equal(saved.time,raw.time)
            assert saved[VAR].attrs["source_role"]=="model_estimate"
            answers.append(saved[VAR].values.copy())
    np.testing.assert_array_equal(answers[0],answers[2])
    change=float(abs(answers[0]-answers[1]).max());assert change>.30
    extra={}
    if a==MEAN:
        diff=float(abs(answers[0]-answers[-1]).max());assert diff>.18
        extra["B_only"]=diff
    record("STATION50V6_DESKTOP",rid=rid,A_only=change,NC=True,independent_roles=len(roles),**extra)


@pytest.mark.parametrize("rid",["06-065","06-085"])
@pytest.mark.parametrize("fault,match",[("same","不增加信息|no new information"),("UTC","UTC differs"),
                                         ("outside","outside the actual"),("original source alias","without observations")])
def test_idw_never_reuses_or_extrapolates_a_centre_plan(rid,fault,match):
    from dataclasses import replace
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.core.schemas import EcoDataBundle
    from test_batch021_history_output_directions import run
    from test_remediation001_station_centre_handoffs import geometry

    a,b=PAIRS[rid]
    raw,m,g=shape("spatial.regrid.nearest")
    if fault=="same":g=geometry(m.lat.values,m.lon.values,"different file but same centres",raw.time.values)
    if fault=="UTC":g=geometry(g.lat.values,g.lon.values,"wrong UTC geometry",raw.time.values+np.timedelta64(8,"m"))
    if fault=="outside":g=g.assign_coords(lat=g.lat.values-.15)
    if fault=="original source alias":g=g.assign_attrs(source_id=raw.attrs["source_id"])
    ctx=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(m.lat.values),tuple(m.lon.values),
                         model_constraints={"unit":"K"},parameters={"target_grid":m,I_END:g})
    with pytest.raises(ValueError,match=match):
        run(ctx,graph(("A",a,["source:0"],{}),("B",b,["A"],{})))
