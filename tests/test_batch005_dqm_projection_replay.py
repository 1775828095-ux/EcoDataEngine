"""Real batch 5 #54: approved nonnegative projection, independent early DQM fitting."""
from io import BytesIO
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.open_source_bias import _run_xsdba_isolated
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources

VAR="precipitation"
A="constraint.series_nonnegative"
B="bias.xsdba_dqm"
SOURCE="same-station-forecast-v2"
REG=platform_registry()

def rain(start,length,role,*,bad_bias=False):
    dates=pd.date_range(start,periods=length,freq="D")
    i=np.arange(length,dtype=float)
    state=4.5+.30*np.sin(i*.40)+.31*np.cos(.23*i)
    if role=="application":
        values=state.copy()+.04*np.sin(.18*i)
        values[[2,15,29]]=[-.4,-.6,-.9]
    elif role=="historical_simulation":
        values=state.copy()
        if not bad_bias:
            values[[1,11,23,40,53]]=[-.7,-.3,-.5,-.8,-.2]
    elif role=="training_reference":
        values=(1.0 if bad_bias else 6.1)+.25*np.sin(i*.42+.1)+.38*np.cos(i*.19-.1)
    else:
        values=6.0+.2*np.cos(i*.23)+.14*np.sin(i*.12)
    attrs=dict(units="mm/day",physical_variable="precipitation_amount",physical_definition="UTC 24-hour precipitation total",
               spatial_semantics="point",temporal_semantics="accumulation",time_basis="UTC",data_kind="continuous")
    ds=xr.Dataset({VAR:(("time",),values,attrs), "time_bounds":(("time","bnds"),
                    np.column_stack([dates.values,(dates+pd.Timedelta(days=1)).values]))},
                  coords=dict(time=dates,lat=39.5,lon=114.7),
                  attrs=dict(time_basis="UTC",station_id="known-gauge-marker-171",crs="EPSG:4326"))
    if role in {"application","historical_simulation"}:
        ds.attrs.update(source_id=SOURCE,source_role="forecast")
    else:
        ds.attrs.update(source_id="independent-earlier-measurement" if role=="training_reference" else "independent-application-holdout",
                        source_role="measured" if role=="training_reference" else "independent_validation")
    if role in {"training_reference","historical_simulation"}:
        ds.attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=SOURCE,ecodata_resource_variable=VAR)
    if role=="training_reference":
        ds.attrs["ecodata_resource_provenance"]="measured"
    if role=="holdout":
        ds.attrs["split"]="holdout"
    ds.time.attrs.update(standard_name="time",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return ds

def cases(*,bad_bias=False):
    return (rain("2025-05-01",40,"application"),
            rain("2023-05-01",80,"historical_simulation",bad_bias=bad_bias),
            rain("2023-05-01",80,"training_reference",bad_bias=bad_bias),
            rain("2025-05-01",40,"holdout"))

def graph(root="source:0",*,replay=True):
    return dict(nodes=[dict(id="a",algorithm=A,parents=[root],parameters={}),
        dict(id="b",algorithm=B,parents=["a"],parameters=dict(nquantiles=10,adjustment_kind="+",
               **({"replay_training_prefix":True} if replay else {})))],output="b")

def context(app,prior=None,reference=None,**params):
    if prior is not None:
        params["prior_resources"]={"historical_simulation":prior,"training_reference":reference}
    return AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",parameters=params)

def checked(folder,datasets):
    for name,ds in datasets.items():
        ds.to_netcdf(folder/(name+".nc"))
    scan,_=Scanner().scan(folder)
    names,approved={},{}
    for i,r in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==VAR)
        fid=f"D{i}.F{j}"
        names[r["name"]]=fid
        approved[fid]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    p=make_field_workflow_protocol(scan,{"fields":[names["app.nc"],names["holdout.nc"]]}, {},approved)
    include_training_resources(scan,p,approved)
    row=field_workflow_option(dict(graph=graph(names["app.nc"],replay=False)),
                              dict(id="batch005-54",field_workflow_protocol=p))
    assert row["automatic_connections"][-1]["fields"]=={
        "historical_simulation":names["hist.nc"],"training_reference":names["observed.nc"]}
    assert row["graph"]["nodes"][-1]["parameters"]["replay_training_prefix"] is True
    return scan,row

def numeric_oracle(app,prior,reference,folder):
    """Independent clipping arithmetic, then execute the exact official DQM worker."""
    folder.mkdir()
    for name,ds in {"sim":app,"hist":prior,"ref":reference}.items():
        field=ds[VAR].copy(deep=True)
        if name!="ref":field.values[:]=np.maximum(field.values,0.)
        field.to_netcdf(folder/(name+".nc"),engine="h5netcdf")
    (folder/"options.json").write_text(json.dumps(dict(method="DetrendedQuantileMapping",nquantiles=10,kind="+")))
    import ecodata.algorithms.open_source_bias as module
    runner=Path(module.__file__).resolve().parents[3]/"tools/run_xsdba_adjustment.py"
    _run_xsdba_isolated(runner,folder)
    with xr.open_dataarray(folder/"corrected.nc",engine="h5netcdf") as value:return value.load()

def test_actual_scanner_auto_development_locked_acceptance_and_complete_readback(tmp_path):
    app,prior,ref,held=cases()
    scan,row=checked(tmp_path,dict(app=app,hist=prior,observed=ref,holdout=held))
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    delivered=field_workflows.selected_result(scan,row)
    report=delivered["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==len(lock.days)
    receipt=report["resources"]["prior_graph_replay"]
    assert receipt["operations"]==[A] and receipt["training_records"]==80
    assert receipt["clipped_historical_values"]==5 and receipt["clipped_application_values"]==3
    assert receipt["measured_reference_unmodified"] and not receipt["used_application_values_for_fitting"]
    assert receipt["historical_source_id"]==SOURCE and receipt["observed_source_id"]!=SOURCE
    assert receipt["training_end"]<receipt["original_application_start"]
    oracle=numeric_oracle(app,prior,ref,tmp_path/"independent-dqm-oracle")
    with xr.open_dataset(BytesIO(delivered["files"][0][1])) as product:
        np.testing.assert_allclose(product[VAR].values,oracle.values,atol=1e-9)
        assert np.isfinite(product[VAR]).all() and (product[VAR]>=0).all()
        np.testing.assert_array_equal(product.time_bounds,app.time_bounds)

@pytest.mark.parametrize("case,reason",[
    ("wrong_station_coordinate","support coordinates differ"),
    ("grid","one located 1D station"),
    ("nan_prior","complete finite"),
    ("negative_measurement","do not clip independent observations"),
    ("held_reference","exclusively split=train"),
    ("interval","24-hour UTC intervals"),
    ("declared_rate","explicitly matching temporal_semantics"),
])
def test_wrong_period_support_or_observations_cannot_fit(case,reason):
    app,prior,ref,_=cases()
    if case=="wrong_station_coordinate":ref=ref.assign_coords(lat=39.6)
    if case=="grid":
        grid=ref[VAR].expand_dims(lat=[39.5],lon=[114.7])
        ref=ref.drop_vars([VAR,"lat","lon"]).assign({VAR:grid})
    if case=="nan_prior":prior[VAR].values[11]=np.nan
    if case=="negative_measurement":ref[VAR].values[8]=-.1
    if case=="held_reference":ref.attrs["split"]="holdout"
    if case=="interval":ref["time_bounds"].values[:,1]-=np.timedelta64(1,"h")
    if case=="declared_rate":prior[VAR].attrs["temporal_semantics"]="rate"
    with pytest.raises(Exception,match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(context(app,prior,ref),graph(),auto_bridge=False)

def test_manually_preclipped_pair_cannot_bypass_graph_replay():
    app,prior,ref,_=cases()
    projector=REG.get(A)
    supplied_app=projector.run(context(app)).data.dataset
    supplied_history=projector.run(context(prior)).data.dataset
    rogue=context(supplied_app,historical_simulation=supplied_history[VAR].assign_attrs(split="train"),
                  training_reference=ref[VAR].assign_attrs(split="train"),calibration_source_id=SOURCE)
    check=REG.get(B).compatibility(rogue)
    assert not check.eligible and any("pre-bound or stale pair" in problem for problem in check.reasons)

def test_only_this_one_projection_can_precede_dqm_replay():
    app,prior,ref,_=cases()
    g=graph()
    g["nodes"].insert(0,dict(id="ordinary-units",algorithm="units.harmonize",parents=["source:0"],parameters={"target_unit":"mm/day"}))
    g["nodes"][1]["parents"]=["ordinary-units"]
    with pytest.raises(Exception,match="only as a single station ratio prefix|exact DQM precipitation projection"):
        UnifiedAlgorithmPipeline(REG).run_graph(context(app,prior,ref),g,auto_bridge=False)

def test_real_dqm_cannot_silently_deliver_negative_precipitation(tmp_path):
    app,prior,ref,_=cases(bad_bias=True)
    unsafe=numeric_oracle(app,prior,ref,tmp_path/"unsafe-oracle")
    assert (unsafe<0).any(),"The negative control must actually reintroduce negative values"
    with pytest.raises(Exception,match="no silent re-projection"):
        UnifiedAlgorithmPipeline(REG).run_graph(context(app,prior,ref),graph(),auto_bridge=False)
