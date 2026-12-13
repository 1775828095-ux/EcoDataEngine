"""Use the ordinary file-scan -> verify -> select entry, not prewired arrays."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import field_workflows
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.io.structures import table_dataset
from test_remediation009_train_metpy import (
    V,QDM,STATS,SERIES,RASTER,BARNES,CRESSMAN,LINEAR,EARLIER,graph,input_data,qdm_case,ctx,execute,
)
from test_remediation009_train_median_extreme import MEDIAN,EXTREME,VAR,samples,fitted


def shapes(root,a,q,g,*,earlier=None,roles=None):
    native_id=a.attrs["source_id"]
    role_attrs=lambda ds,role,var:ds.assign_attrs(ecodata_resource_for=native_id,
                                                    ecodata_resource_variable=V,
                                                    ecodata_resource_role=role)
    files={"current.nc":(a,V),
           "predictions-geometry.nc":(role_attrs(g.assign(geom=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),{"units":"1"})),
                                               "target_grid",V).assign_attrs(ecodata_resource_provenance="geometry"),"geom"),
           "observed-current.nc":(role_attrs(table_dataset(q).assign_attrs(q.attrs),"observations",V),"value")}
    if earlier is not None:
        h,o,p=(earlier[k] for k in ("historical_simulation","training_reference",EARLIER))
        files.update({"native-calendar-earlier.nc":(role_attrs(h,"historical_simulation",V).assign_attrs(ecodata_resource_provenance="model_estimate"),V),
                      "independent-centre-measurements.nc":(role_attrs(o,"training_reference",V),V),
                      "stations-earlier.nc":(role_attrs(table_dataset(p).assign_attrs(p.attrs),EARLIER,V),"value")})
    return files


def scan_graph(tmp_path,files,nodes,*,unit):
    for n,(x,v) in files.items():x.to_netcdf(tmp_path/n)
    scan,_=Scanner().scan(tmp_path);ids,review={},{}
    for i,row in enumerate(scan["rows"],1):
        word=files[row["name"]][1]
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==word)
        ids[row["name"]]=key=f"D{i}.F{j}"
        review[key]=dict(variable_name=word,header=f.get("original_header",word))
    proto=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{"target_unit":unit},review)
    nodes[0]["parents"]=[ids["current.nc"]]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output=nodes[-1]["id"])),
          dict(id="c009-automatically-matched-native-fields",field_workflow_protocol=proto))
    return scan,row


@pytest.mark.parametrize("method",["statistics","qdm","series-noop","raster-noop"])
def test_normal_automatic_daily_station_routes(tmp_path,method):
    if method=="qdm":
        d,q,g,prior=qdm_case(1)
        nodes=graph(LINEAR,QDM,nquantiles=10)
        case="10-024"
    elif method=="statistics":
        d,q,g=input_data(1);prior=None
        nodes=graph(BARNES,STATS,statistic="mean",target_frequency="7D",temporal_semantics="state")
        case="10-021"
    else:
        one=method=="raster-noop"
        d,q,g=input_data(1,pm=True,single=one);prior=None
        nodes=graph(CRESSMAN if one else BARNES, RASTER if one else SERIES)
        case="09-088" if one else "09-083"
    files=shapes(tmp_path,d,q,g,earlier=prior)
    scan,row=scan_graph(tmp_path,files,nodes,unit=d[V].attrs["units"])
    contracts=row["resource_bindings"]
    needed={"target_grid","observations"} | ({EARLIER,"historical_simulation","training_reference"} if prior else set())
    assert needed<=set(contracts),row
    field_workflows.verify(scan,[row])
    if method.endswith("noop"):
        assert not row["field_trial_passed"]
        assert row["field_trials"][-1]["failure"]["category"]=="no_new_information",row["field_trials"]
        print(json.dumps(dict(case=case,desktop_auto_skip=True,independently_linked_roles=len(contracts))))
        return
    assert row["field_trial_passed"],row["field_trials"]
    got=field_workflows.selected_result(scan,row)
    proof,=got["original_report"]
    assert proof["output_read_back"] and proof["formal_acceptance"]["score"]["status"]=="not_scored"
    lock=scan["_workflow_sample_locks"][(row["task"],V)]
    if method=="statistics":assert len(lock.days)==7
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    assert set(contracts.values())<=set(dict(lock.sources))
    n=graph(LINEAR,QDM,replay_training_prefix=True,nquantiles=10) if prior else nodes
    if not prior:n[0]["parents"]=["source:0"]
    direct,_=execute(ctx(d,q,g,**({"prior_resources":prior} if prior else {})),*n)
    with xr.open_dataset(BytesIO(got["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[V],direct[V],atol=1e-9)
        np.testing.assert_array_equal(reopened.time,direct.time)
    print(json.dumps(dict(case=case,desktop_auto=True,locked_days=len(lock.days),readback=True,formal_scored=False)))


def test_median_extreme_autopairs_real_quartets_after_lock(tmp_path):
    d,h,r,g=samples(1)
    # Distinct whole-labeled subsequent timeline; deliberately provide enough
    # real hot/cold clusters both before and inside the frozen execution window.
    n=810
    time=d.time.values[0]+np.arange(n)*np.timedelta64(1,"D")
    orig=d
    d=d.isel(time=np.arange(n)%d.sizes["time"]).assign_coords(time=time)
    d.time.attrs.update(orig.time.attrs)
    d["time_bounds"]=(("time","bounds"),np.column_stack((time,time+np.timedelta64(1,"D"))))
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2010-01-01"
    g=g.assign(geom=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),{"units":"1"})).assign_attrs(
       ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
       ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR)
    files={"current.nc":(d,VAR),"median-geometry.nc":(g,"geom"),"earlier-modeled.nc":(h,VAR),"earlier-measured.nc":(r,VAR)}
    tags=graph(MEDIAN,EXTREME,cluster_thresh="290 K",q_thresh=.75,frac=.30,power=1.,nquantiles=10)
    scan,row=scan_graph(tmp_path,files,tags,unit="K")
    assert {"target_grid","historical_simulation","training_reference"}<=row["resource_bindings"].keys()
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)>=365 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    selected=field_workflows.selected_result(scan,row)
    rep,=selected["original_report"]
    assert rep["formal_acceptance"]["score"]["status"]=="not_scored" and rep["output_read_back"]
    oracle=fitted(d,h,r,g.drop_vars("geom")).data.dataset
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as f:
        np.testing.assert_allclose(f[VAR],oracle[VAR],atol=1e-9)
        np.testing.assert_array_equal(f.time_bounds,d.time_bounds)
    print(json.dumps(dict(case="10-009",desktop_auto=True,locked_days=len(lock.days),readback=True,formal_scored=False)))


def test_eqm_ordinary_auto_earlier_and_current_measurements(tmp_path):
    from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE,ORDINARY_TARGET
    from test_remediation009_train_eqm_ordinary_and_double import native,E,OK
    from test_batch027_affine_and_eqm_physical_routes import VAR as PHOTO
    from test_batch021_history_output_directions import graph as actual_graph,run as actual_run

    c,d,q,a,b=native(1)
    target=c.parameters[ORDINARY_TARGET]
    role=lambda x,r,p:x.assign_attrs(ecodata_resource_for=d.attrs["source_id"],
                       ecodata_resource_variable=PHOTO,ecodata_resource_role=r,ecodata_resource_provenance=p)
    tor=target.assign(geometry=(("lat","lon"),np.ones((len(target.lat),len(target.lon))),{"units":"1"}))
    q=q.copy();q.time=q.time.dt.tz_localize(None) if getattr(q.time.dt,"tz",None) else q.time
    q.attrs.setdefault("time_basis","UTC")
    q.attrs.setdefault("temporal_semantics","instantaneous")
    ref,hist=(c.parameters[k] for k in ("training_reference","historical_simulation"))
    earlier=lambda f: f.to_dataset(name=PHOTO).assign_attrs(source_id=f.attrs["source_id"],
          source_role=f.attrs["source_role"],split="train",crs="EPSG:4326",time_basis="UTC")
    h=role(earlier(hist),"historical_simulation","model_estimate")
    r=role(earlier(ref),"training_reference","measured")
    files={"current.nc":(d,PHOTO),"independent-target.nc":(role(tor,ORDINARY_TARGET,"geometry"),"geometry"),
           "prior-native.nc":(h,PHOTO),"prior-observation.nc":(r,PHOTO),
           "current-instruments.nc":(role(table_dataset(q).assign_attrs(q.attrs),ORDINARY_RESOURCE,"measured"),"value")}
    nodes=graph(E,OK,variogram_model="linear");nodes[0]["parameters"]=a[3]
    scan,row=scan_graph(tmp_path,files,nodes,unit="K")
    assert {ORDINARY_RESOURCE,ORDINARY_TARGET,"training_reference","historical_simulation"}<=set(row["resource_bindings"])
    field_workflows.verify(scan,[row]); assert row["field_trial_passed"],row["field_trials"]
    found=field_workflows.selected_result(scan,row)
    result=actual_run(c,actual_graph(a,b)).data.dataset
    with xr.open_dataset(BytesIO(found["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[PHOTO],result[PHOTO],atol=1e-9)
        np.testing.assert_array_equal(reopened.time,result.time)
    assert not scan.get("_workflow_sample_locks")
    print(json.dumps(dict(case="09-077",desktop_auto=True,readback=True,formal_scored=False,scoped_one_epoch=True)))
