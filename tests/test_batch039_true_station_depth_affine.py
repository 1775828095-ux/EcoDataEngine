"""All true half-day depths and distinct earlier co-located measured training archives."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph,netcdf
from test_batch030_half_day_station_prior_ratio import source,context,VAR

AFF="bias.prior_series_affine"
ORIGINAL="temporal.semantic_resample"
LEGAL=(ORIGINAL,"temporal.semantic")

def inputs():
    d=source("2025-05-01",72,"application")
    h=source("2022-03-01",96,"historical_simulation")
    o=source("2022-03-01",96,"training_reference")
    j=np.arange(len(h.time))
    h[VAR].values[:]=2.6+.012*j+1.2*np.cos(.23*j)+.53*np.sin(.098*j+.3)
    o[VAR].values[:]=.88+1.38*h[VAR].values+.091*np.cos(.36*j+.71)
    return d,h,o

def spec(op,root="source:0",opt_in=True):
    early=("day",op,[root],dict(target_time_frequency="1D"))
    downstream=("fit",AFF,["day"],dict(replay_training_prefix=True) if opt_in else {})
    return graph(early,downstream)

@pytest.mark.parametrize("op",LEGAL)
def test_same_kernel_actual_day_totals_change_only_corresponding_affine_day(op):
    d,h,o=inputs();c=context(d,h,o);f=run(c,spec(op));y=f.data.dataset
    proof=f.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[op] and proof["training_records"]==96
    assert proof["historical_source_id"]!=proof["observed_source_id"]
    assert proof["verified_wet_day_affine"] and proof["used_application_values_for_fitting"] is False
    slope,intercept=np.polyfit(h[VAR].values.reshape(-1,2).sum(1),o[VAR].values.reshape(-1,2).sum(1),1)
    assert slope>0 and intercept>=0
    np.testing.assert_allclose(y[VAR],d[VAR].values.reshape(-1,2).sum(1)*slope+intercept,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(y.time_bounds,np.column_stack([d.time_bounds.values[::2,0],d.time_bounds.values[1::2,1]]))
    bump=d.copy(deep=True);bump[VAR].values[15]+=.84
    alt=run(replace(c,sources=(EcoDataBundle(bump),)),spec(op)).data.dataset
    diff=(alt[VAR]-y[VAR]).values
    np.testing.assert_allclose(diff,np.eye(len(y.time))[7]*.84*slope,rtol=0,atol=1e-10)
    independent=o.copy(deep=True);independent[VAR].values[:]+=.31
    alt2=run(context(d,h,independent),spec(op)).data.dataset
    np.testing.assert_allclose(alt2[VAR]-y[VAR],.62,rtol=0,atol=1e-9)
    netcdf(y,VAR)
    print(json.dumps(dict(case=4 if op==ORIGINAL else 59,earlier_real_half_days=192,earlier_paired_true_days=96,
        true_current_daily_totals=72,only_A_one_half_day_moves_B_mm=float(diff[7]),
        independently_vary_earlier_observed_only_moves_B_mm=.62,NetCDF=True)))

@pytest.mark.parametrize("fault,reason",[("dry","positive wet days"),("negative","nonnegative intercept"),
    ("future","end before"),("shifted","different physical station|same station"),("protected","Protected|train"),
    ("incomplete","complete pairs"),("bad_aggregate","explicit daily"),("flat","varied actual earlier")])
def test_039_affine_never_uses_dry_held_future_or_partial_bins(fault,reason):
    d,h,o=inputs();s=spec(ORIGINAL)
    if fault=="dry":d[VAR].values[10:12]=0
    if fault=="negative":o[VAR].values[:]=h[VAR].values[:]*1.5-.8
    if fault=="future":h=source("2025-05-01",96,"historical_simulation")
    if fault=="shifted":o=o.assign_coords(lon=o.lon+.013)
    if fault=="protected":o.attrs["split"]="holdout"
    if fault=="incomplete":h=h.isel(time=slice(1,None))
    if fault=="bad_aggregate":s["nodes"][0]["parameters"]["target_time_frequency"]="6h"
    if fault=="flat":o[VAR].values[:]=4.5
    with pytest.raises(ValueError,match=reason):
        run(context(d,h,o),s)

@pytest.mark.parametrize("op",LEGAL)
def test_039_scanner_automatic_verified_station_and_actual_locked_formal_scoring(tmp_path,op):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    d,h,o=inputs()
    # Independently measured formal days are distinct from the earlier
    # gauge values. Prepare daily interval arithmetic without ever passing
    # these labels into the trial or calibration roles.
    raw_hold=source("2025-05-01",72,"holdout")
    g=spec(op);held=run(context(raw_hold),dict(nodes=g["nodes"][:1],output="day")).data.dataset
    held=held.assign_coords(lat=raw_hold.lat,lon=raw_hold.lon)
    held[VAR].attrs["physical_definition"]="Precipitation depth over one complete UTC calendar day at the verified station"
    held.attrs.update(source_role="independent_validation",split="holdout",ecodata_resource_provenance="measured")
    held.time.encoding["units"]=held.time_bounds.encoding["units"]="hours since 2000-01-01"
    for name,z in dict(app=d,model=h,earlier=o,holdout=held).items():z.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,checked={},{}
    for i,f in enumerate(scan["rows"],1):
        j,x=next((j,x) for j,x in enumerate(f["fields"],1) if x["name"]==VAR)
        fid=f"D{i}.F{j}";ids[f["name"]]=fid;checked[fid]=dict(variable_name=VAR,header=x.get("original_header",VAR))
    prompt=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["holdout.nc"]]},
                    {"target_unit":"mm","target_time_frequency":"1D"},checked)
    include_training_resources(scan,prompt,checked)
    row=field_workflow_option(dict(graph=spec(op,ids["app.nc"],False)),
                    dict(id="same-explicit-native-B39-prior-affine",field_workflow_protocol=prompt))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["model.nc"],training_reference=ids["earlier.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    y=field_workflows.selected_result(scan,row);info=y["original_report"][0];fit=info["resources"]["prior_graph_replay"]
    assert fit["observed_source_id"]==o.attrs["source_id"]!=held.attrs["source_id"]
    assert fit["used_application_values_for_fitting"] is False
    assert info["formal_acceptance"]["score"]["status"]=="scored" and info["formal_acceptance"]["score"]["pairs"]==len(lock.days)
    expected=run(context(d,h,o),spec(op)).data.dataset
    with xr.open_dataset(BytesIO(y["files"][0][1])) as ds:
        np.testing.assert_allclose(ds[VAR],expected[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(ds.time_bounds,expected.time_bounds)
        assert ds[VAR].attrs["spatial_semantics"]=="point_estimate"
