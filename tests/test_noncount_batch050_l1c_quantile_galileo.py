"""Official CPU Nano using actual matched calibrated L1C TOA, not former L2A labels."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo_s2_radiometry import OPTICAL,COLLECTION,official_s2_scales
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report

V="B2"; E="galileo_embedding"
T=pd.Timestamp("2024-01-03T19:12")
MODEL="controlled-original-harmonized-l1c-modeled-tile-B50"
CLOCK={"timezone":"UTC","time_basis":"UTC"}

def tile(times,origin,role,*,physical_l1c=True):
    yy,xx=np.indices((8,8))
    u=np.arange(len(times))[:,None,None]
    values=(.12+.013*yy+.017*xx+.0032*yy*xx+.032*np.sin(.56*u+.31*yy)+.022*np.cos(.27*u+.54*xx))
    data=xr.Dataset(coords=dict(time=times,lat=37.8+np.arange(8)*.0002702,lon=-123.33+np.arange(8)*.0003405),
            attrs=dict(CLOCK,crs="EPSG:4326",source_id=origin,source_role=role,workflow_field_name=V))
    data.time.attrs.update(CLOCK)
    for i,(band,color) in enumerate(OPTICAL.items()):
        shift=.072*i+.019*i*np.sin(.33*xx-.43*yy+.12*i)
        field=values+shift
        if role=="measured":
            field=1.08*values+.036+.012*np.cos(.23*u+.1*xx)+shift
        data[band]=(("time","lat","lon"),field,dict(CLOCK,units="1",
           physical_definition=f"Controlled separately paired {color} response at its original named acquisition UTC",
           physical_variable=f"sentinel2_{color}_"+("top_of_atmosphere_reflectance" if physical_l1c else "surface_reflectance"),
           spatial_semantics="grid_estimate",temporal_semantics="instantaneous",data_kind="continuous",
           source_role=role,source_id=origin,crs="EPSG:4326"))
        if physical_l1c:
            data[band].attrs.update(radiometry_collection=COLLECTION,processing_level="L1C",
                    radiometry_representation="toa_reflectance_fraction",toa_dn_scale=.0001,toa_dn_offset=0.)
        if role!="model_estimate":
            data[band].attrs.update(split="train")
    return data

def fixture(*,physical_l1c=True):
    before=pd.date_range(T,periods=96,freq="5D")
    now=pd.date_range(T+pd.Timedelta(days=130*5),periods=8,freq="5D")
    later=tile(now,MODEL,"model_estimate",physical_l1c=physical_l1c)
    old=tile(before,MODEL,"historical_simulation",physical_l1c=physical_l1c)
    measured=tile(before,"separately-measured-original-l1c-blue-sensor-prior-B50","measured",physical_l1c=physical_l1c)
    path=os.environ.get("ECODATA_B50_L1C_OFFICIAL_NANO")
    p=dict(training_reference=measured[V],historical_simulation=old[V],calibration_source_id=MODEL)
    if path: p["official_repo_path"]=path
    return AlgorithmContext((EcoDataBundle(later),),V,"continuous",parameters=p),later,old[V],measured[V]

def step(imp):
    return ("A","bias.xsdba_"+imp,["source:0"],dict(nquantiles=15,adjustment_kind="+"))

def route(c,raw,imp,epoch):
    ctx=replace(c,sources=(EcoDataBundle(raw),),variable=E)
    a=step(imp)
    s=("scene","bridge.select_time",["A"],dict(timestamps=[str(epoch)]))
    b=("B","features.galileo_nano",["scene"],dict(reference_group="S2_RGB",input_resolution_m=30,patch_size=2,month=pd.Timestamp(epoch).month-1))
    return run(ctx,graph(a,s,b))

def compare_payload(out,label):
    file,_=artifact(out,label,E);_,content=file
    with xr.open_dataset(BytesIO(content)) as restored:
        np.testing.assert_array_equal(restored[E],out[E])
        assert restored[E].shape==(4,4,128) and restored[E].attrs.get("units")=="1"
        np.testing.assert_array_equal(restored.lat,out.lat)
        np.testing.assert_array_equal(restored.lon,out.lon)
        if "time" in out:np.testing.assert_array_equal(restored.time,out.time)
    outdir=os.getenv("ECODATA_B50_L1C_EVIDENCE_DIR")
    if outdir:
        (Path(outdir)/label).write_bytes(content)
    return hashlib.sha256(content).hexdigest()

def official():
    if not os.getenv("ECODATA_B50_L1C_OFFICIAL_NANO"):
        pytest.skip("Pinned verified official CPU weights not supplied")
    import torch
    torch.set_num_threads(1)
    assert torch.__version__.endswith("+cpu")

@pytest.mark.parametrize("impl",["qdm","dqm"])
def test_baseline_observes_l1c_prior_wrong_phase_rejection(impl):
    c,a,h,r=fixture()
    other=h.assign_coords(time=h.time+np.timedelta64(12,"m"))
    obs=r.assign_coords(time=r.time+np.timedelta64(12,"m"))
    with pytest.raises(ValueError,match="same actual UTC cadence and phase"):
        run(replace(c,parameters=dict(c.parameters,historical_simulation=other,training_reference=obs)),graph(step(impl)))

@pytest.mark.parametrize("imp,legacy_id",[("qdm",36),("dqm",72)])
def test_actual_registered_l1c_galileo_replay_not_only_simple_named_band(imp,legacy_id):
    official()
    c,raw,older,obs=fixture()
    epoch=raw.time.values[4]
    a=run(c,graph(step(imp))).data.dataset
    result=route(c,raw,imp,epoch)
    calc=result.data.dataset
    assert np.isfinite(calc[E]).all() and calc[E].shape==(4,4,128)
    assert calc.time.ndim==0 and calc.time.values==epoch and calc.time.attrs["timezone"]=="UTC"
    receipt=backend_report(result,step(imp)[1])
    assert receipt.get("verified_harmonized_l1c_toa_prior_only")
    assert a[V].attrs["source_role"]=="model_estimate" and a[V].attrs["processing_level"]=="L1C"
    assert not a[V].attrs.get("split")
    for q in ("B3","B4"):
        xr.testing.assert_identical(a[q],raw[q])
    np.testing.assert_array_equal(a.time,raw.time)
    raw_only=raw.copy(deep=True);raw_only[V].values[4,2:6,2:6]+=.081
    g=route(c,raw_only,imp,epoch).data.dataset
    da=float(abs(g[E]-calc[E]).max());assert da>.006
    ds=[]
    for j in ("B3","B4"):
        moved=raw.copy(deep=True);moved[j].values[4,2:6,2:6]+=.11
        av=run(replace(c,sources=(EcoDataBundle(moved),)),graph(step(imp))).data.dataset
        np.testing.assert_array_equal(av[V],a[V])
        answer=route(c,moved,imp,epoch).data.dataset
        effect=float(abs(answer[E]-calc[E]).max());assert effect>.008
        ds.append(effect)
    altered=obs.copy(deep=True);altered.values[:,3:6,2:6]+=.05
    altered_c=replace(c,parameters=dict(c.parameters,training_reference=altered))
    ao=route(altered_c,raw,imp,epoch).data.dataset
    earlier_only=float(abs(ao[E]-calc[E]).max());assert earlier_only>.005
    sha=compare_payload(calc,f"B50-{legacy_id:03}-L1C-registered-Nano.nc")
    print("true_l1c "+json.dumps(dict(B50_id=legacy_id,method=imp,earlier_native_epochs=len(older.time),
       calibrated_later_original_RGB_UTC=str(epoch),A_B2_only=da,B3_only=ds[0],B4_only=ds[1],
       earlier_independent_training_sensitivity=earlier_only,NC=True,NC_sha256=sha,shape=list(calc[E].shape))))

@pytest.mark.parametrize("fault,reason",[("l2a","harmonized L1C TOA"),("grid","wavelength-compatible"),
    ("crs","same approved CRS"),("held","independent earlier measured"),("future","strictly before"),
    ("encoding","CF scale/offset"),("band","harmonized L1C TOA"),("dn-fit","decoded TOA fractions")])
def test_calibration_cannot_switch_l1c_domain_grid_dates_or_physical_scale(fault,reason):
    c,d,h,r=fixture()
    if fault=="l2a":r=r.assign_attrs(physical_variable="sentinel2_blue_surface_reflectance",processing_level="L2A")
    if fault=="grid":r=r.assign_coords(lat=r.lat+.00005)
    if fault=="crs":h=h.assign_attrs(crs="EPSG:32610")
    if fault=="held":r=r.assign_attrs(split="holdout")
    if fault=="future":
        for array in (r,h):assert array.time.ndim==1
        r=r.assign_coords(time=r.time+np.timedelta64(800,"D"));h=h.assign_coords(time=h.time+np.timedelta64(800,"D"))
    if fault=="encoding":
        r=r.copy(deep=True);r.encoding.update(add_offset=-.1)
    if fault=="band":r=r.assign_attrs(physical_variable="sentinel2_green_top_of_atmosphere_reflectance")
    if fault=="dn-fit":
        h=h.copy(deep=True);h.values[:]*=10_000
        h=h.assign_attrs(units="DN",radiometry_representation="harmonized_toa_dn")
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=dict(c.parameters,training_reference=r,historical_simulation=h)),graph(step("qdm")))

def test_l2a_still_valid_for_prior_calibration_but_is_not_galileo_l1c():
    from test_batch050_s2_optical_prior_qdm_dqm import context as ground
    c,data,_,_=ground()
    out=run(c,graph(step("qdm")))
    q=out.data.dataset
    assert backend_report(out,step("qdm")[1])["verified_same_band_optical_prior_only"]
    assert not backend_report(out,step("qdm")[1]).get("verified_harmonized_l1c_toa_prior_only")
    assert q[V].attrs["physical_variable"]=="sentinel2_blue_surface_reflectance"
    assert float(abs(q[V]-data[V]).max())>.01
    x=tile(pd.DatetimeIndex(q.time.values),MODEL,"model_estimate",physical_l1c=False).isel(time=0,lat=slice(0,4),lon=slice(0,4))
    x["B2"]=q["B2"].isel(time=0)
    c,_,_,_=fixture(physical_l1c=False)
    xds=replace(c,sources=(EcoDataBundle(x),),variable=E)
    with pytest.raises(ValueError,match="L1C TOA"):
        run(xds,graph(("B","features.galileo_nano",["source:0"],dict(reference_group="S2_RGB",patch_size=2))))

def test_harmonized_native_DN_1800_and_fully_decoded_018_match_official_model_boundary():
    official()
    c,raw,_,_=fixture();x=raw.isel(time=4).copy(deep=True)
    y=x.copy(deep=True)
    for n in OPTICAL:
        original=np.round(x[n].values*10_000).astype(np.uint16)
        if n=="B2":original[0,0]=1800
        x[n].values[:]=original/10_000.
        y[n]=x[n].copy(data=original)
        y[n].attrs.update(units="DN",radiometry_representation="harmonized_toa_dn")
    assert int(y.B2[0,0])==1800 and float(x.B2[0,0])==.18
    # Round-trip true stored DN integer and true decoded fractions before running
    # exactly the same official tensor pipeline, without an extra offset.
    def reopen(ds):
        content=ds.to_netcdf(engine="h5netcdf")
        with xr.open_dataset(BytesIO(content)) as fresh:
            return fresh.load()
    x,y=reopen(x),reopen(y)
    assert official_s2_scales(x)["B2"]==("toa_reflectance_fraction",10_000.)
    assert official_s2_scales(y)["B2"]==("harmonized_toa_dn",1.)
    node=("B","features.galileo_nano",["source:0"],dict(reference_group="S2_RGB",patch_size=2,input_resolution_m=30))
    p=replace(c,variable=E)
    a=run(replace(p,sources=(EcoDataBundle(x),)),graph(node)).data.dataset
    b=run(replace(p,sources=(EcoDataBundle(y),)),graph(node)).data.dataset
    np.testing.assert_array_equal(a[E],b[E])
    print("official_dn_fraction "+json.dumps(dict(official_embedding_max_difference=float(abs(a[E]-b[E]).max()),
          boundary_declared_dn=1800,boundary_declared_fraction=.18,
          raw_input_encodings_reopened=True,NC_sha256=compare_payload(a,"L1C-DN-fraction-identical-Nano.nc"))))

def test_actual_original_companion_cannot_be_a_different_acquisition():
    official()
    c,raw,_,_=fixture();epoch=raw.time.values[4]
    wrong=raw.copy(deep=True)
    wrong.B4.attrs["acquisition_utc"]=str(epoch+np.timedelta64(12,"m"))
    with pytest.raises(ValueError,match="different acquisition UTC"):
        route(c,wrong,"qdm",epoch)

def test_ordinary_scanner_reports_where_auto_roles_are_not_yet_available(tmp_path):
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.field_workflows import verify,TRIAL_ERRORS
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.workflow_alternatives import include_training_resources
    c,raw,h,r=fixture()
    raw.to_netcdf(tmp_path/"a-current-original-s2-rgb.nc")
    for role,band in (("historical_simulation",h),("training_reference",r)):
        ds=band.to_dataset(name="B2").assign_attrs(unit="1",crs="EPSG:4326",source_id=band.attrs["source_id"],
          source_role=band.attrs["source_role"],split="train",ecodata_resource_role=role,
          ecodata_resource_for=MODEL,ecodata_resource_variable="B2",
          ecodata_resource_provenance=band.attrs["source_role"])
        ds.to_netcdf(tmp_path/f"{role}.nc")
    scan,_=Scanner().scan(tmp_path)
    approved={};fields={}
    for i,row in enumerate(scan["rows"],1):
        for j,field in enumerate(row["fields"],1):
            name=field["name"]
            fid=f"D{i}.F{j}"
            approved[fid]=dict(variable_name=name,header=field.get("original_header", name))
            if row["name"]=="a-current-original-s2-rgb.nc" and name in OPTICAL:
                fields[name]=fid
    context=dict(fields=list(fields.values()))
    protocol=make_field_workflow_protocol(scan,context,{},approved)
    include_training_resources(scan,protocol,approved)
    time=raw.time.values[4]
    definitions=dict(reference_group="S2_RGB",input_resolution_m=30,patch_size=2,month=pd.Timestamp(time).month-1)
    graph_nodes=[dict(id="blue",algorithm="bias.xsdba_qdm",parents=[fields["B2"]],parameters=dict(nquantiles=20)),
        dict(id="b2",algorithm="bridge.select_time",parents=["blue"],parameters=dict(timestamps=[str(time)])),
        dict(id="b3",algorithm="bridge.select_time",parents=[fields["B3"]],parameters=dict(timestamps=[str(time)])),
        dict(id="b4",algorithm="bridge.select_time",parents=[fields["B4"]],parameters=dict(timestamps=[str(time)])),
        dict(id="embedding",algorithm="features.galileo_nano",parents=["b2","b3","b4"],parameters=definitions)]
    entry=dict(graph=dict(nodes=graph_nodes,output="embedding"),variable=E)
    try:
        option=field_workflow_option(entry,dict(id="whole-live-ordinary-optional-Nano-probe",field_workflow_protocol=protocol))
        verify(scan,[option])
        assert not option.get("field_trial_passed"),"If this changes, independently verify actual numeric scope and still no scoring leakage."
        why=option["field_trials"][-1]["failure"]
        info=dict(stage="actual Verify",failure=why,automatic=option.get("automatic_connections",[]))
    except TRIAL_ERRORS as exc:
        info=dict(stage="graph admission",failure=str(exc))
    print("ordinary_optical_probe "+json.dumps(info,default=str,ensure_ascii=False))
