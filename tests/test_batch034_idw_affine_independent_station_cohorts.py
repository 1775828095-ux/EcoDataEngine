"""Two independent actual same-UTC station cohorts: IDW A and numeric affine B."""
from dataclasses import replace
from io import BytesIO
import numpy as np,pandas as pd,xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
from ecodata.desktop.scan import Scanner
from ecodata.io.structures import table_dataset
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.pair_processing import artifact


def run_graph(context, *steps):
    nodes=[dict(id=i,algorithm=a,parents=p,parameters=k) for i,a,p,k in steps]
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,
        dict(nodes=nodes,output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def output_report(report, algorithm):
    return next(step["outputs"]["field"]["metadata"]["report"]
                for step in report["trace"] if step["operation"]==algorithm)


def as_artifact(dataset,name,variable,expected,check):
    saved,_=artifact(dataset,name+".nc",variable)
    with xr.open_dataset(BytesIO(saved[1])) as d:
        np.testing.assert_allclose(d[variable],expected,rtol=0,atol=1e-9)
        check(d)

from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR

A="fusion.idw";B="bias.station_affine"
FIRST=[(0,0),(0,5),(5,0),(5,5),(2,2),(3,3),(0,2),(5,3)]
SECOND=[(1,1),(1,4),(4,1),(4,4),(2,4),(3,1)]
A0=("A",A,["source:0"],{}); B0=("B",B,["A"],{})

def actual(*,move_a=0.,move_b=0.,bad=None):
    d=physical_grid("2025-06-17T16:20",1,instantaneous=True).isel(time=0)
    d.attrs.update(source_id="genuine-target-geometry-separate-from-instruments")
    time=pd.Timestamp(d.time.values)
    rows=[]
    for i,(row,col) in enumerate(FIRST):
        rows.append(dict(station_id=f"A-original-train-probe-{i}",longitude=d.lon.values[col],latitude=d.lat.values[row],time=time.isoformat()+"Z",
             source_role="measured",variable="air_temperature",unit="K",split="train",qc_flag="VALID",
             value=281.+.51*i+.16*np.cos(.81*i)+(move_a if i==4 else 0.)))
    x=pd.DataFrame(rows)
    shared=dict(source_role="measured",crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    x.attrs.update(**shared,source_id="independent-real-interpolation-cohort-A",ecodata_resource_role="observations")
    c=AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",observations=x,
                       parameters=dict(observation_crs="EPSG:4326"),model_constraints=dict(unit="K"))
    est=run_graph(c,A0).data.dataset
    # B's distinct true instruments: fixed values with a known model relation
    # only in the original control. An altered A case doesn't regenerate B.
    base=est if not move_a else actual()[3]
    ys=[]
    for j,(row,col) in enumerate(SECOND):
        ys.append(dict(station_id=f"B-separately-measured-current-probe-{j}",latitude=d.lat.values[row],longitude=d.lon.values[col],
                       time=(time+pd.Timedelta(minutes=13 if bad=="wrong_time" else 0)).isoformat()+"Z",
                       source_role="measured",variable="air_temperature",unit="K",qc_flag="VALID",split="train",
                       value=.78*base[VAR].values[row,col]+62.4+(move_b if j==0 else 0.)))
    if bad in {"overlap_id","overlap_location"}:
        q=rows[0]
        if bad=="overlap_id":ys[0]["station_id"]=q["station_id"]
        else:
            for key in ("latitude","longitude"):ys[0][key]=q[key]
    p=pd.DataFrame(ys);p.attrs.update(**shared,source_id=x.attrs["source_id"] if bad=="same_source" else "unrelated-affine-B-network",
                       ecodata_resource_role="calibration_observations",ecodata_resource_provenance="measured",
                       ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR)
    ds=table_dataset(p,crs="EPSG:4326").assign_attrs(p.attrs)
    if bad!="missing_calibration":c=replace(c,parameters=dict(c.parameters,calibration_observations=ds))
    return d,x,ds,est,c

def graph_probe(**kw):
    d,o,cal,a,c=actual(**kw)
    r=run_graph(c,A0,B0);x=r.data.dataset
    fit=output_report(r.report,B)
    return a,x,fit

def desktop(p,**kw):
    p.mkdir()
    d,o,cal,a,c=actual(**kw)
    od=table_dataset(o,crs="EPSG:4326").assign_attrs(**o.attrs,ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR)
    d.to_netcdf(p/"a-geometry.nc");od.to_netcdf(p/"b-station-catalogue-for-A.nc");cal.to_netcdf(p/"c-different-B-measurements.nc")
    sc,_=Scanner().scan(p)
    ids=[next(f"D{i}.F{j}" for j,z in enumerate(s["fields"],1) if z["name"]==v)
         for i,(s,v) in enumerate(zip(sc["rows"],(VAR,"value","value")),1)]
    fields={k:dict(variable_name=v) for k,v in zip(ids,(VAR,"value","value"))}
    pp=make_field_workflow_protocol(sc,dict(fields=ids),{},fields)
    g=dict(nodes=[dict(id="A",algorithm=A,parents=[ids[0]],parameters={}),dict(id="B",algorithm=B,parents=["A"],parameters={})],output="B")
    r=field_workflow_option(dict(graph=g,variable=VAR,resource_bindings=dict(
       observations=ids[1],calibration_observations=ids[2])),
       dict(id="two-distinct-independent-station-cohorts",field_workflow_protocol=pp))
    verify(sc,[r])
    if not r.get("field_trial_passed"):
        return None,dict(public_verify=False,refusal=r["field_trials"][-1]["failure"]["reason"])
    try:picked=selected_result(sc,r)
    except ValueError as error:return None,dict(public_verify=True,public_selected=False,refusal=str(error))
    rep=picked["original_report"][0];assert rep["output_read_back"] and not rep.get("formal_acceptance")
    assert [x["algorithm"] for x in rep["public_executed_graph"]["nodes"]]==[A,B]
    with xr.open_dataset(BytesIO(picked["files"][0][1])) as f:return f.load(),dict(public_verify=True,public_selected=True,NetCDF=True)

def witness(p,*,require_protection=False):
    a,x,fit=graph_probe()
    np.testing.assert_allclose(x[VAR],.78*a[VAR]+62.4,rtol=0,atol=1e-9)
    assert fit['training_count']==6 and fit["scoped_calibration_observations"]
    as_artifact(x,"actual-IDW-and-distinct-measured-affine",VAR,.78*a[VAR]+62.4,lambda z:np.testing.assert_array_equal(z.time,a.time))
    da=float(abs(graph_probe(move_a=3.)[1][VAR]-x[VAR]).max());assert da>.2
    db=float(abs(graph_probe(move_b=.63)[1][VAR]-x[VAR]).max());assert db>.05
    dispositions={}
    for wrong in ["same_source","overlap_id","overlap_location","wrong_time","missing_calibration"]:
        try:graph_probe(bad=wrong)
        except ValueError as exc:dispositions[wrong]=str(exc)
        else:
            if require_protection:raise AssertionError("circular IDW point fit accepted "+wrong)
            dispositions[wrong]="unsafe accepted"
    z,pub=desktop(p/"ordinary")
    if z is not None:
        np.testing.assert_allclose(z[VAR],x[VAR],rtol=0,atol=1e-9)
        alt,_=desktop(p/"ordinary-only-A",move_a=3.)
        np.testing.assert_allclose(alt[VAR],graph_probe(move_a=3.)[1][VAR],rtol=0,atol=1e-9)
        other,_=desktop(p/"ordinary-only-B",move_b=.63)
        np.testing.assert_allclose(other[VAR],graph_probe(move_b=.63)[1][VAR],rtol=0,atol=1e-9)
    return dict(A=A,B=B,real_registered_output_NetCDF=True,ordinary=pub,protected=require_protection,
                independent_A_train_count=8,independent_B_reference_count=6,A_only_effect_K=da,B_only_effect_K=db,
                wrong_roles_and_time_disposition=dispositions)
def test_idw_to_affine_two_distinct_verified_cohorts_changes_ordinary_product(tmp_path):
    result=witness(tmp_path,require_protection=True)
    assert result["ordinary"]["public_selected"] and result["ordinary"]["NetCDF"]
    assert result["independent_A_train_count"]==8 and result["independent_B_reference_count"]==6


def test_ordinary_idw_to_affine_wrong_clock_or_same_raw_station_refused(tmp_path):
    for bad,why in [("wrong_time","times differ"),("overlap_location","overlap"),("same_source","independent measured")]:
        output,receipt=desktop(tmp_path/bad,bad=bad)
        assert output is None and not receipt["public_verify"]
        assert why in receipt["refusal"],receipt
