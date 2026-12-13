"""Exercise auto file binding in the normal desktop given-graph path."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import field_workflows
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.algorithms import native_metpy_daily as met
from ecodata.algorithms import native_cressman_calendar as cal
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
from test_batch021_history_output_directions import run
from test_remediation002_spatial_quantile import setup
from test_remediation009_train_desktop import scan_graph,shapes
from test_remediation009_train_metpy import V,ctx,execute,graph
from test_remediation010_train_stations import CASES,daily,hourly,route_opts,LIN
from test_remediation010_train_calendar import actual as native_calendar,call as registered_calendar
from test_remediation010_train_extreme_and_fallback import (
    A as EXT,B as BIL,VAR,extreme_route,genuine_grid,fallback_cases,fallback_witness,FB)


def check_result(scan,row,field,expected,i,*,minimum=None):
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    chosen=field_workflows.selected_result(scan,row)
    reported,=chosen["original_report"]
    assert reported["output_read_back"]
    if minimum:
        lock=scan["_workflow_sample_locks"][(row["task"],field)]
        assert len(lock.days)>=minimum and set(lock.days).isdisjoint(set().union(*scan["_workflow_development_days"].values()))
        assert set(row["resource_bindings"].values())<=set(dict(lock.sources))
        assert reported["formal_acceptance"]["score"]["status"]=="not_scored"
    else:
        lock=None
        assert not scan.get("_workflow_sample_locks")
    with xr.open_dataset(BytesIO(chosen["files"][0][1])) as nc:
        np.testing.assert_allclose(nc[field],expected[field],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(nc.time,expected.time)
        if "time_bounds" in expected:
            np.testing.assert_array_equal(nc.time_bounds,expected.time_bounds)
    print(json.dumps(dict(case=i,desktop_auto=True,locked_days=len(lock.days) if lock else None,
                          readback=True,formal_scored=False,inserted_station_bridge=i=="10-059")))


@pytest.mark.parametrize("i",CASES)
def test_automatic_daily_station_and_separate_prior_networks(tmp_path,i):
    a,b=CASES[i]
    d,q,g,prior=daily(1,b,app_days=810 if b==met.EXTREME else None)
    n=graph(a,b,**route_opts(b))
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g,earlier=prior),n,unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations","training_reference","historical_simulation",met.EARLIER}
    p,_=execute(ctx(d,q,g,prior_resources=prior),*graph(a,b,**route_opts(b)))
    check_result(scan,row,V,p,i,minimum=365 if b==met.EXTREME else 5)


def test_automatic_hourly_linear_distinct_query_clock(tmp_path):
    d,q,g=hourly(1)
    times=[d.time.values[3]+np.timedelta64(19,"m"),d.time.values[5]+np.timedelta64(42,"m")]
    pref={TARGETS:[str(t) for t in times]}
    n=graph(met.LINEAR,LIN,**pref)
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g),n,unit="K")
    assert {"target_grid","observations"}<=set(row["resource_bindings"])
    p,_=execute(ctx(d,q,g),*graph(met.LINEAR,LIN,**pref))
    check_result(scan,row,V,p,"10-066")


def test_auto_locates_calendar_at_same_independent_physically_measured_site(tmp_path):
    d,q,g,r,site,_=native_calendar(1)
    r=r.assign_attrs(ecodata_resource_for=d.attrs["source_id"],
        ecodata_resource_variable=V,ecodata_resource_role="training_reference")
    files=shapes(tmp_path,d,q,g);files["earlier-measured-site.nc"]=(r,V)
    scan,row=scan_graph(tmp_path,files,graph(cal.CRESSMAN,cal.B),unit="K")
    assert {"target_grid","observations","training_reference"}<=set(row["resource_bindings"])
    assert [x["algorithm"] for x in row["graph"]["nodes"]]==[cal.CRESSMAN,cal.BRIDGE,cal.B]
    p,_=registered_calendar(d,q,g,r,site)
    check_result(scan,row,V,p,"10-059")


def prep_long(d,n=810):
    clock=d.time.values[0]+np.arange(n)*np.timedelta64(1,"D")
    raw=d
    d=d.isel(time=np.arange(n)%d.time.size).assign_coords(time=clock)
    d.time.attrs.update(raw.time.attrs)
    d["time_bounds"]=(("time","bounds"),np.column_stack([clock,clock+np.timedelta64(1,"D")]))
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2010-01-01"
    return d


def test_original_extreme_and_bilinear_automatically_uses_real_two_grids(tmp_path):
    d,h,r,g=genuine_grid(0);d=prep_long(d)
    f=g.assign(geometry=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),{"units":"1"})).assign_attrs(
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")
    files={"current.nc":(d,VAR),"earlier-actual.nc":(r,VAR),"earlier-model.nc":(h,VAR),"target.nc":(f,"geometry")}
    scan,row=scan_graph(tmp_path,files,extreme_route()["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid","historical_simulation","training_reference"}
    target=run(setup(d,h,r,g),extreme_route()).data.dataset
    check_result(scan,row,VAR,target,"10-037",minimum=365)


def test_both_original_fallback_histories_automatically_bound_for_dqm(tmp_path):
    a,p,h,o,r=fallback_cases(1)
    from test_batch025_extreme_preserve_roles_and_real_fallback import V as R
    a[R].values[49]=np.nan
    inputs={"current-primary.nc":a,"current-donor.nc":p,"older-primary.nc":h,"older-donor.nc":o,"earlier-observed.nc":r}
    for name,ds in inputs.items():ds.to_netcdf(tmp_path/name)
    scan,_=Scanner().scan(tmp_path);ids,review={},{}
    for j,s in enumerate(scan["rows"],1):
        k,field=next((k,f) for k,f in enumerate(s["fields"],1) if f["name"]==R)
        ids[s["name"]]=key=f"D{j}.F{k}";review[key]=dict(variable_name=R,header=field.get("original_header",R))
    pcol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{"target_unit":"mm"},review)
    n=graph(FB.A,FB.DQM,nquantiles=10)
    n[0].update(parents=[ids["current-donor.nc"],ids["current-primary.nc"]],parameters={"primary_index":1})
    row=field_workflow_option(dict(graph=dict(nodes=n,output="B")),
            dict(id="c010-two-fallback-originals",field_workflow_protocol=pcol))
    assert set(row["resource_bindings"])=={"historical_simulation","training_reference",FB.DONOR_HISTORY}
    compare=fallback_witness(a,p,h,o,r,1).data.dataset
    check_result(scan,row,R,compare,"10-049",minimum=5)
