"""Actual same-site historical replay, not obtained by casting a model as measured."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import AREAL, graph, run
from test_batch025_survey_ratio_and_epoch_guard import POINTS, AFFINE, MONTHLY, paired_survey, scfg, direct_bilinear

CASES=[(15,AFFINE),(34,MONTHLY)]


def physics(n=730):
    app,earlier,survey,reference=paired_survey()
    # Separate hypothetical gauge with positive independent offset and smooth
    # seasonal wetness; not derived from current trial or any sampled output.
    reference[AREAL].values[:,0]+=2.3+.48*np.sin((reference.time.dt.month.values-1)/12*2*np.pi)
    if n!=730:earlier,reference=(d.isel(time=slice(0,n)) for d in (earlier,reference))
    return app,earlier,survey,reference


def proposal(consumer,replay=True,method="linear",parents=None):
    A=("sample",POINTS,parents or ["source:0","source:1"],dict(method=method))
    B=("replayed",consumer,["sample"],dict(replay_training_prefix=True) if replay else {})
    return graph(A,B)


def oracle(app,earlier,geo,gauge,consumer):
    app_values=direct_bilinear(app,geo)
    native=direct_bilinear(earlier,geo)
    truth=gauge[AREAL].values[:,0]
    if consumer==AFFINE:
        slope,offset=np.polyfit(native,truth,1)
        assert slope>0 and offset>0
        return app_values*slope+offset, np.full(len(app_values),slope)
    m=earlier.time.dt.month.values
    factors=np.asarray([truth[m==i].sum()/native[m==i].sum() for i in range(1,13)])
    slope=factors[app.time.dt.month.values-1]
    return app_values*slope,slope


@pytest.mark.parametrize("ordinal,B",CASES)
def test_actual_surveyed_rain_selected_point_earlier_affine_or_monthly_fit(ordinal,B):
    app,hist,geo,obs=physics()
    result=run(scfg(app,hist,geo,obs),proposal(B))
    ds=result.data.dataset
    expected,slope=oracle(app,hist,geo,obs,B)
    np.testing.assert_allclose(ds[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
    assert ds[AREAL].shape==(42,1) and ds.station_id.item()==geo.station_id.item()
    assert ds[AREAL].attrs["spatial_semantics"]=="point_estimate" and ds.attrs["source_role"]=="model_estimate"
    report=result.report["resource_preparation"]["prior_graph_replay"]
    assert report["training_records"]==730 and report["operations"]==[POINTS]
    assert report["verified_survey_geometry"]["paired_single_site"] and not report["used_application_values_for_fitting"]
    assert not report["verified_survey_geometry"]["created_measurements"]
    assert report["verified_survey_geometry"]["measured_source_id"]==obs.attrs["source_id"]
    if B==MONTHLY:
        assert report["complete_earlier_utc_calendar_years"]==[2022,2023]
        assert report["confirmed_calendar_months"]==list(range(1,13))
    changed=app.copy(deep=True);changed[AREAL].values[7,1,1]+=.87
    moved=run(scfg(changed,hist,geo,obs),proposal(B)).data.dataset
    d=(moved[AREAL]-ds[AREAL]).values[:,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]>.2
    np.testing.assert_allclose(d,(direct_bilinear(changed,geo)-direct_bilinear(app,geo))*slope,rtol=0,atol=1e-10)
    old=obs.copy(deep=True)
    if B==AFFINE:
        old[AREAL].values+=.42
        want=expected+.42
    else:
        old[AREAL].values[old.time.dt.month.values==3]*=1.035
        want=expected*np.where(app.time.dt.month.values==3,1.035,1.)
    refit=run(scfg(app,hist,geo,old),proposal(B)).data.dataset
    assert np.any(abs((refit[AREAL]-ds[AREAL]).values)>1e-10)
    np.testing.assert_allclose(refit[AREAL].values[:,0],want,rtol=0,atol=1e-10)
    file,_=artifact(ds,"real-earlier-affine-or-monthly-at-same-geographic-site.nc",AREAL)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        np.testing.assert_allclose(reopened[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.time_bounds,app.time_bounds)
        assert reopened.station_id.item()==geo.station_id.item()


@pytest.mark.parametrize("B",[AFFINE,MONTHLY])
@pytest.mark.parametrize("issue,reason",[
    ("untested_method","linear sampler"),("wrong_site","station IDs differ"),("wrong_value_role","measured"),
    ("incomplete_year","complete earlier UTC year|complete earlier UTC calendar year"),
    ("old_fit","actual same-prefix"),("test","split=train|protected"),("wrong_clock","UTC midnight|24-hour|interval|Time bounds"),
])
def test_guard_same_sampler_true_disjoint_data_and_roles(B,issue,reason):
    a,h,g,y=physics()
    kwargs={}
    if issue=="untested_method":kwargs.update(method="nearest")
    if issue=="wrong_site":y=y.assign_coords(station_id=("point",["non-selected-site"]))
    if issue=="wrong_value_role":y.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if issue=="incomplete_year":h,y=(d.isel(time=slice(1,360)) for d in (h,y))
    if issue=="test":y.attrs["split"]="holdout"
    if issue=="wrong_clock":y.time_bounds.values[:,1]-=np.timedelta64(2,"h")
    c=scfg(a,h,g,y)
    if issue=="old_fit":
        kwargs.update(replay=False)
        vals=(dict(affine_slope=xr.DataArray(1.1),affine_intercept=xr.DataArray(.2)) if B==AFFINE else
              dict(monthly_ratio=("month",np.full(12,1.2))))
        state=xr.Dataset(vals,attrs=dict(training_end=str(h.time.values[-1]),calibration_source_id=a.attrs["source_id"]),
                         coords={"month":np.arange(1,13)} if B==MONTHLY else {})
        c=replace(c,parameters=dict(fitted_state=state))
    with pytest.raises(ValueError,match=reason):
        run(c,proposal(B,**kwargs))


def test_affine_cannot_manufacture_negative_rain_at_zero_boundary():
    a,h,g,y=physics()
    # Strongly greater variation paired with small dry-gauge values would fit
    # a negative intercept: program must not quietly clamp to force success.
    vals=direct_bilinear(h,g)
    y[AREAL].values[:,0]=1.5+2.1*(vals-vals.min())
    assert np.polyfit(vals,y[AREAL].values[:,0],1)[1]<0
    with pytest.raises(ValueError,match="zero boundary"):
        run(scfg(a,h,g,y),proposal(AFFINE))


@pytest.mark.parametrize("B",[AFFINE,MONTHLY])
def test_desktop_automatic_survey_lookup_earlier_pair_and_readback(B,tmp_path):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,hist,geo,obs=physics();expected,_=oracle(app,hist,geo,obs,B)
    locator=geo.drop_vars("station_id").assign(surveyed_location_id=("point",geo.station_id.values))
    for tag,d in dict(app=app,hist=hist,survey=locator,obs=obs).items():
        d.to_netcdf(tmp_path/(tag+".nc"))
    scan,_=Scanner().scan(tmp_path);ids={};checked={}
    for i,row in enumerate(scan["rows"],1):
        name="surveyed_location_id" if row["name"]=="survey.nc" else AREAL
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        checked[fid]=dict(variable_name=name,header=f.get("original_header",name))
    protocol=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["survey.nc"]]},{"target_unit":"mm/day"},checked)
    include_training_resources(scan,protocol,checked)
    g=proposal(B,replay=False,parents=[ids["app.nc"],ids["survey.nc"]])
    option=field_workflow_option(dict(graph=g),dict(id="verified-early-surveyed-affine-monthly",field_workflow_protocol=protocol))
    assert option["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["obs.nc"])
    field_workflows.verify(scan,[option]);assert option["field_trial_passed"],option["field_trials"]
    final=field_workflows.selected_result(scan,option)
    assert final["original_report"][0]["output_read_back"]
    with xr.open_dataset(BytesIO(final["files"][0][1])) as output:
        assert output[AREAL].attrs["spatial_semantics"]=="point_estimate"
        np.testing.assert_allclose(output[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(output.time_bounds,app.time_bounds)
