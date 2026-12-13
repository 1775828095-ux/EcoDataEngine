"""Do not count separate kernels, unsupported earlier replay, or one station as a map."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle008_conservative_station import fixture as native_area
from test_remediation50_cycle008_honest_points import _native_station_background,_controls,step,_safe_sealed,V

AFFINE="fusion.station_grid_affine"
RATIO="fusion.station_grid_ratio"
MONTH="fusion.station_grid_monthly_ratio"
MEAN="spatial.xarray_mean"
QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"


@pytest.mark.parametrize("alt",[0,1])
def test_C10_station_ratio_product_does_not_supply_gridded_spatial_mean(tmp_path,alt):
    ctx,point,older,ref=_native_station_background(tmp_path/"real-site",RATIO,bool(alt))
    a=step("A",RATIO,["source:0","source:1"])
    actual=run(ctx,graph(a)).data.dataset
    vals=point[V].values
    finite=np.isfinite(vals)
    np.testing.assert_array_equal(actual[V].values[finite],vals[finite])
    assert np.isfinite(actual[V]).all() and (~finite).sum()==3
    compatible,b,guard,sep=_controls(ctx,actual,"10-042",alt,MEAN)
    with pytest.raises(ValueError,match=guard):
        run(compatible,graph(a,b))
    with pytest.raises(ValueError,match=guard):
        run(compatible,graph(a,step("units","units.harmonize",["A"],{"target_unit":"cm/day"}),
                             step("B",MEAN,["units"])))
    g=compatible.parameters["target_grid"]
    with pytest.raises(ValueError,match="one point axis|Point source|lat/lon"):
        run(replace(compatible,sources=(*compatible.sources,EcoDataBundle(g))),
            graph(a,step("fake_grid","bridge.points_to_grid",["A","source:2"],{"method":"linear"}),
                  step("B",MEAN,["fake_grid"])))
    print("REM50C10 "+json.dumps(dict(original_id="10-042",alt=alt,A_actual_station_fills=(~finite).sum().item(),
      real_prior_pairs=len(ref.time),original_measurements_preserved=True,B_separate_actual_area_source_moved=sep,
      direct_physical_bridge_reopened_negative=True,NC=True,registered=True)))


def earlier_same_area(grid,v,*,shift,obs_change):
    model=grid.copy(deep=True)
    orig=model.time
    model.coords["time"]=orig-shift
    model.time.attrs.update(orig.attrs)
    model.time_bounds.values[:]-=shift
    model.attrs.update(training_end=str(pd.Timestamp(model.time.values[-1])),split="train",source_role="simulation")
    model[v].attrs.update(split="train")
    measurements=model.copy(deep=True)
    ident="original-separated-earlier-native-areal-measurement"
    measurements.attrs.update(source_id=ident,source_role="measured",ecodata_resource_provenance="measured")
    times=np.arange(len(model.time))[:,None,None]
    vals=model[v].values
    measurements[v].values[:]=(1.07+.021*np.mod(times,8))*vals + .63 + .59*np.sin(.17*vals)+obs_change
    measurements[v].attrs.update(source_id=ident,source_role="measured",ecodata_resource_provenance="measured")
    return model,measurements


def typed_a(c,grid,method,name="A"):
    return run(replace(c,sources=(EcoDataBundle(grid),)),graph(step(name,method,["source:0"]))).data.dataset


@pytest.mark.parametrize("case,a,b",[("10-038",QDM,RATIO),("10-058",DQM,AFFINE),("10-073",SCALING,MONTH)])
@pytest.mark.parametrize("alt",[False,True])
def test_C10_actual_area_xsdba_and_raw_site_fits_individually_but_no_unchecked_station_refit(tmp_path,case,a,b,alt):
    # 6×6 complete area model with proper WGS84 source extents and a
    # different point gauge at real matching days; no manufacture of area.
    folder=tmp_path/"complete-separate-physical-assets"
    _,_,app,old,gauge,older_gauge,_=native_area(folder,alt=alt)
    locked=folder/"f-locked-exam-original.nc"
    held=sha256(locked.read_bytes()).hexdigest()
    a_history,a_reference=earlier_same_area(old,V,shift=np.timedelta64(451 if alt else 438,"D"),obs_change=0.)
    assert a_history.time_bounds.values[-1,1]<old.time_bounds.values[0,0]<app.time_bounds.values[0,0]
    assert len({app.attrs["source_id"],a_reference.attrs["source_id"],gauge.attrs["source_id"]})==3
    assert np.array_equal(a_history.time_bounds,a_reference.time_bounds)
    context=AlgorithmContext((EcoDataBundle(app),),V,"continuous",
        parameters=dict(historical_simulation=a_history[V],training_reference=a_reference[V],nquantiles=10,
                calibration_source_id=app.attrs["source_id"]),model_constraints=dict(nonnegative=True,unit="mm/day"))
    out=typed_a(context,app,a)
    aff=float(abs(out[V]-app[V]).max())
    assert aff>.2 and np.isfinite(out[V]).all()
    a_nc=_safe_sealed(out,V)
    replayed=typed_a(context,old,a)
    assert np.array_equal(replayed.time_bounds,old.time_bounds)
    assert replayed.attrs["bias_adjustment_applied"]==a
    _safe_sealed(replayed,V)
    original_b=dict(training_reference=older_gauge,historical_simulation=old)
    loc=dict(target_lat=tuple(gauge.lat.values),target_lon=tuple(gauge.lon.values))
    combined=replace(context,sources=(EcoDataBundle(app),EcoDataBundle(gauge)),
          parameters={**context.parameters,"allow_training":True,"sampling":"nearest","prior_resources":original_b},**loc)
    bb=step("B",b,["source:0","source:1"])
    bare=run(combined,graph(bb)).data.dataset
    good=np.isfinite(gauge[V].values)
    np.testing.assert_array_equal(bare[V].values[good],gauge[V].values[good])
    assert np.isfinite(bare[V]).all() and (~good).sum()==4
    netcdf(bare,V)
    old_changed=older_gauge.copy(deep=True);old_changed[V].values[:,0,0]+=.62
    side=replace(combined,parameters={**combined.parameters,
                "prior_resources":dict(original_b,training_reference=old_changed)})
    alt_b=run(side,graph(bb)).data.dataset
    numerical_b=float(abs(bare[V]-alt_b[V]).max())
    assert numerical_b>.2

    # Independent mathematical witness only, not a platform success. Change
    # A's own oldest independent area labels and replay A on both current
    # and the second, B-specific old native area window. Same-site pair and
    # field sample are real; no private capability token is forged for B.
    target={k:float(gauge[k].item()) for k in ("lat","lon")}
    def candidate_prediction(current,previous):
        z=current[V].sel(**target,method="nearest").values
        u=previous[V].sel(**target,method="nearest").values
        measured=older_gauge[V].values[:,0,0]
        if b==AFFINE:
            return np.polyval(np.polyfit(u,measured,1),z)
        if b==RATIO:
            return z*measured.sum()/u.sum()
        prior_month=pd.DatetimeIndex(previous.time_bounds.values[:,0]).month.to_numpy()
        current_month=pd.DatetimeIndex(current.time_bounds.values[:,0]).month.to_numpy()
        c=np.array([measured[prior_month==k].sum()/u[prior_month==k].sum() for k in range(1,13)])
        return z*c[current_month-1]
    variant=a_reference[V].copy(deep=True)
    variant.values[:]+=.64+.41*np.sin(a_history[V].values*.60)+.14*np.cos(np.arange(len(variant.time))*.47)[:,None,None]
    amended=replace(context,parameters={**context.parameters,"training_reference":variant})
    both=candidate_prediction(out,replayed)
    changed_fit=candidate_prediction(typed_a(amended,app,a),typed_a(amended,old,a))
    missing=(~good)[:,0,0]
    proof_manual_effect=float(np.max(abs(changed_fit[missing]-both[missing])))
    proof_manual_bypass=float(np.max(abs(both[missing]-bare[V].values[missing,0,0])))
    assert np.isfinite(changed_fit).all() and np.isfinite(both).all()
    with pytest.raises(ValueError,match="Already modified grid|second bias correction|matching prior fitting distribution"):
        run(combined,graph(step("A",a,["source:0"]),step("B",b,["A","source:1"])))
    # Supplying detached older and newer calibrated products is not a
    # receipt that the registered B received the actual A recipe and earlier
    # fit. The separate old gauge has not become the areal target.
    again=replace(combined,sources=(EcoDataBundle(a_nc),EcoDataBundle(gauge)),
          parameters={**combined.parameters,"prior_resources":dict(original_b,historical_simulation=replayed)})
    with pytest.raises(ValueError,match="Already modified grid|second bias correction|matching prior fitting distribution"):
        run(again,graph(bb))
    assert sha256(locked.read_bytes()).hexdigest()==held
    print("REM50C10 "+json.dumps(dict(original_id=case,alt=alt,pair_member_ids_independent=True,
      A_original_area_distribution_moves_quantities=aff,A_actual_earlier_physics_replayed_individually=True,
      A_independent_old_area_pairs=len(a_history.time),B_true_older_separate_gauge_days=len(older_gauge.time),
      B_older_gauge_only_new_values_diff=numerical_b,original_stations_preserved_and_four_true_gaps=True,
      experimental_independent_formula_not_pipeline=True,oracle_A_older_area_only_change=proof_manual_effect,
      oracle_with_A_vs_actual_raw_bypass=proof_manual_bypass,
      unsupported_no_unlicensed_refitted_chain=True,actual_day_bounds=True,holdout_unchanged=True,
      NC=True,registered=True)))
