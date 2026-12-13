"""Actual independently fit complete alternatives do not justify a second same-purpose correction."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.quality_aware import fit_affine_source
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch011_unit_affine_daily_dqm import dqm_fixture,repaired,VAR,SIM
from test_batch021_history_output_directions import graph,netcdf,run
import test_remediation50_cycle004_range_replay as station_control

RATIO="bias.prior_series_ratio"
MONTHLY="bias.prior_series_monthly_ratio"
BE="bias.prior_series_affine"
STATION="fusion.station_grid_affine"
GUARD="Already calibrated distribution|second bias correction"


def stage(name,method,*parents,**opts):
    return name,method,list(parents),opts


def true_independent_series_histories(alt):
    app,old,gauge,held=dqm_fixture()
    app=app.assign({VAR:repaired(app)});old=old.assign({VAR:repaired(old)})
    app.attrs["source_role"]="forecast"
    if alt:
        stamp=np.timedelta64(388,"D")
        for d in (old,gauge):
            previous=d.time.copy(deep=True)
            d.coords["time"]=previous-stamp
            d.time.attrs.update(previous.attrs)
            d["time_bounds"].values[:]-=stamp
        old[VAR].values[:,0,0]+=.24*np.sin(np.arange(old.sizes["time"])*.32)
        gauge[VAR].values[:,0,0]+=.37+.21*np.cos(np.arange(gauge.sizes["time"])*.27)
        app[VAR].values[:,0,0]+=.33*np.cos(np.arange(app.sizes["time"])*.43)
    assert np.array_equal(old.time_bounds,gauge.time_bounds)
    a_model,b_model=[old[VAR].isel(time=part) for part in (slice(0,365),slice(365,None))]
    a_truth,b_truth=[gauge[VAR].isel(time=part).copy(deep=True) for part in (slice(0,365),slice(365,None))]
    a_truth.attrs.update(source_id="original-earlier-calibration-paired-set-A",source_role="measured",split="train")
    b_truth.attrs.update(source_id="separate-older-independent-calibration-paired-set-B",source_role="measured",split="train")
    assert not set(a_truth.time.values)&set(b_truth.time.values)
    assert not set(a_truth.time.values)&set(held.time.values)
    assert not set(b_truth.time.values)&set(held.time.values)
    assert old.time_bounds.values[-1,1]<app.time_bounds.values[0,0]
    s,h=fit_affine_source(b_model.values.ravel(),b_truth.values.ravel())
    ratio=float(a_truth.sum()/a_model.sum())
    monthly=(a_truth.groupby("time.month").sum()/a_model.groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    assert monthly.dims==("month",) and monthly.month.values.tolist()==list(range(1,13))
    seed=dict(calibration_source_id=SIM,unit="mm/day",split="train")
    state_a=xr.Dataset(dict(mean_ratio=xr.DataArray(ratio),monthly_ratio=monthly),
                       attrs=dict(seed,training_end=str(a_model.time.values[-1]),actual_fit_source_id=a_truth.attrs["source_id"]))
    state_b=xr.Dataset(dict(affine_slope=xr.DataArray(s),affine_intercept=xr.DataArray(h)),
                       attrs=dict(seed,training_end=str(b_model.time.values[-1]),actual_fit_source_id=b_truth.attrs["source_id"]))
    c=AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",model_constraints={})
    return c,app,held,state_a,state_b


@pytest.mark.parametrize("ident,method",[("06-034",RATIO),("06-044",MONTHLY)])
@pytest.mark.parametrize("alt",[False,True])
def test_real_prior_scaling_and_prior_affine_are_alternatives_not_same_distribution_stack(ident,method,alt):
    c,app,held,sa,sb=true_independent_series_histories(alt)
    held_snapshot=sha256(held[VAR].values.tobytes()+held.time.values.tobytes()).hexdigest()
    A=stage("A",method,"source:0")
    solo_B=stage("B",BE,"source:0")
    first=run(replace(c,parameters=dict(fitted_state=sa)),graph(A)).data.dataset
    single=run(replace(c,parameters=dict(fitted_state=sb)),graph(solo_B)).data.dataset
    a=float(abs(first[VAR]-app[VAR]).max());b=float(abs(single[VAR]-app[VAR]).max())
    assert min(a,b)>.3
    netcdf(first,VAR);netcdf(single,VAR)
    both=xr.merge([sb,sa],combine_attrs="override")
    serial=replace(c,parameters=dict(fitted_state=both))
    with pytest.raises(ValueError,match=GUARD):
        run(serial,graph(A,stage("B",BE,"A")))
    middle=stage("units","units.harmonize","A",target_unit="cm/day")
    conversion=run(serial,graph(A,middle)).data.dataset
    np.testing.assert_allclose(conversion[VAR],.1*first[VAR],atol=1.e-10,rtol=0)
    with pytest.raises(ValueError,match=GUARD):
        run(serial,graph(A,middle,stage("B",BE,"units")))
    with xr.open_dataset(BytesIO(artifact(first,"reviewed-old-calibrated-stage.nc",VAR)[0][1])) as nc:
        replay=replace(serial,sources=(EcoDataBundle(nc.load()),))
        with pytest.raises(ValueError,match=GUARD):
            run(replay,graph(solo_B))
    assert sha256(held[VAR].values.tobytes()+held.time.values.tobytes()).hexdigest()==held_snapshot
    print(json.dumps(dict(original_id=ident,alt=alt,A_standalone=a,B_standalone=b,
         independent_original_early_pair_counts=[365,365],separate_prior_roles=True,
         direct_unit_bridge_detached_refused=True,holdout_unchanged=True,NC=True,registered=True)))


def _read(path):
    with xr.open_dataset(path) as d:
        return d.load()


@pytest.mark.parametrize("alt",[False,True])
def test_06029_mixed_measured_A_cannot_be_used_as_second_prior_affine_application(tmp_path,alt):
    folder=tmp_path/"checked"
    station_control.scenario(folder,STATION,alt=alt,bypass=True)
    app,point,old,reference=[_read(folder/n) for n in
         ["a-grid.nc","b-current-gauge.nc","c-older-grid.nc","d-earlier-gauge.nc"]]
    v=station_control.V
    app[v].attrs["source_role"]="simulation"
    native_model=app.sel(lat=point.lat,lon=point.lon).copy(deep=True)
    native_model[v].attrs.update(spatial_semantics="point",source_role="model_estimate")
    model_id="independent-raw-modeled-station-series"
    native_model.attrs.update(source_role="model_estimate",source_id=model_id,station_id=point.attrs["station_id"])
    # B's independent fit is derived from its own real modeled point and
    # old measured point controls, not from A's mixed output or accept labels.
    prior_model=old[v].values[:,1,1]*1.13+.41
    independent_old_values=1.21*prior_model+.86+.068*np.cos(np.arange(len(old.time))*.21)
    cutoff_days=slice(0,len(old.time)//2)
    source_time=reference.time_bounds.values
    assert source_time[cutoff_days][-1,1]<app.time_bounds.values[0,0]
    slope,offset=fit_affine_source(prior_model[cutoff_days],independent_old_values[cutoff_days])
    attrs=dict(calibration_source_id=model_id,training_end=str(reference.time.values[cutoff_days][-1]),
               true_independent_reference="independent-old-B-station-product",unit="mm/day",split="train")
    coefficients=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset)),attrs=attrs)
    bctx=AlgorithmContext((EcoDataBundle(native_model),),v,"continuous",parameters=dict(fitted_state=coefficients))
    b=run(bctx,graph(stage("B",BE,"source:0"))).data.dataset
    assert float(abs(b[v]-native_model[v]).max())>1
    netcdf(b,v)

    # Even binding the coefficient file to the stated A-product source ID
    # cannot make the mixed calibrated product a lawful untreated input.
    alternate_binding=coefficients.assign_attrs(calibration_source_id=point.attrs["source_id"])
    scope=dict(allow_training=True,sampling="nearest",fitted_state=alternate_binding,
               prior_resources=dict(training_reference=reference,historical_simulation=old))
    c=AlgorithmContext((EcoDataBundle(app),EcoDataBundle(point)),v,"continuous",
        target_lat=tuple(point.lat.values),target_lon=tuple(point.lon.values),
        parameters=scope,model_constraints=dict(nonnegative=True))
    sa=stage("A",STATION,"source:0","source:1")
    product=run(c,graph(sa)).data.dataset
    known=np.isfinite(point[v].values)
    np.testing.assert_array_equal(product[v].values[known],point[v].values[known])
    assert np.isfinite(product[v]).all()
    netcdf(product,v)
    unsafe=float(np.max(abs((product[v].values*slope+offset)[known]-point[v].values[known])))
    assert unsafe>1.
    with pytest.raises(ValueError,match=GUARD):
        run(c,graph(sa,stage("B",BE,"A")))
    with xr.open_dataset(BytesIO(artifact(product,"unambiguous-mixed-station-product.nc",v)[0][1])) as nc:
        replay=replace(c,sources=(EcoDataBundle(nc.load()),),parameters=dict(fitted_state=alternate_binding))
        with pytest.raises(ValueError,match=GUARD):
            run(replay,graph(stage("B",BE,"source:0")))
    print(json.dumps(dict(original_id="06-029",alt=alt,A_recovered_day_count=int((~known).sum()),
        B_original_model_standalone=float(abs(b[v]-native_model[v]).max()),
        naive_second_step_would_change_unprocessed_measurements_by=unsafe,
        reproduced_joint_and_reopened_refusal=True,earlier_A_days=len(old.time),
        independent_B_fit_days=len(prior_model[cutoff_days]),NC=True,registered=True)))
