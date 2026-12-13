"""Complete input controls keep dedicated station computations from masquerading as grids."""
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
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle007_repeat_guard import (
    real_native_rain_alternatives,EQM,EXTREME,test_same_target_official_fits_run_alone_with_two_earlier_records_but_never_stack as _repeat,
    test_independent_earlier_dynamic_and_daily_temperature_correctors_are_valid_alternatives as _dynamic,
)
from test_remediation50_cycle004_range_replay import scenario as station_scenario,V
from test_workflow_station_grid_pairs import _write
from test_batch025_extreme_preserve_roles_and_real_fallback import V as RAIN

CUBIC="spatial.xarray_cubic"
MIN="spatial.xarray_min"
LINEAR="reconstruction.daily_linear"
SA="fusion.station_grid_affine"
SR="fusion.station_grid_ratio"
PRIOR="bias.prior_series_affine"
PTG="bridge.points_to_grid"


@pytest.mark.parametrize("alt",[0,1])
def test_C8_dynamic_and_eqm_compare_but_dont_stack(tmp_path,alt):
    _dynamic(tmp_path,"08-072",EQM,alt)


def test_C8_EQM_and_official_Extreme_compare_but_dont_repeat(real_native_rain_alternatives):
    _repeat(real_native_rain_alternatives,"08-064",EQM,EXTREME)


def _read(p):
    with xr.open_dataset(p) as d:
        return d.load()


def step(name,algo,parents,params=None):
    return name,algo,list(parents),params or {}


def _hashes(folder):
    return {p:sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.nc")}


def _safe_sealed(ds,var):
    raw=artifact(ds,"physical-control.nc",var)[0][1]
    with xr.open_dataset(BytesIO(raw)) as n:
        result=n.load()
        np.testing.assert_array_equal(result[var],ds[var])
        np.testing.assert_array_equal(result.time_bounds,ds.time_bounds)
        return result


def _native_station_background(path,method,alt):
    station_scenario(path,method,alt=alt,bypass=True)
    app,point,model,measured=[_read(path/name) for name in
           ("a-grid.nc","b-current-gauge.nc","c-older-grid.nc","d-earlier-gauge.nc")]
    params=dict(allow_training=True,sampling="nearest",prior_resources=
            dict(historical_simulation=model,training_reference=measured))
    c=AlgorithmContext((EcoDataBundle(app),EcoDataBundle(point)),V,"continuous",target_lat=tuple(point.lat.values),
        target_lon=tuple(point.lon.values),model_constraints=dict(nonnegative=True),parameters=params)
    return c,point,model,measured


@pytest.mark.parametrize("alt",[False,True])
def test_C8_station_ratio_and_prior_affine_keep_real_measured_days_intact(tmp_path,alt):
    folder=tmp_path/"unmodified-inputs";c,point,model,prior=_native_station_background(folder,SR,alt)
    raw_sha=_hashes(folder)
    a=step("ratio",SR,["source:0","source:1"])
    first=run(c,graph(a)).data.dataset
    known=np.isfinite(point[V].values)
    np.testing.assert_array_equal(first[V].values[known],point[V].values[known])
    assert np.isfinite(first[V]).all() and (~known).sum()>=3
    detached=_safe_sealed(first,V)
    support={k:[float(point[k].item())] for k in ("lat","lon")}
    solo=c.sources[0].dataset.sel(**support).copy(deep=True)
    solo_id="distinct-original-modeled-same-location"
    solo.attrs.update(source_id=solo_id,source_role="model_estimate")
    solo[V].attrs.update(spatial_semantics="point",source_role="model_estimate")
    z=model[V].values[:,1,1]*.86+.75
    older_measured=1.35*z+.42+.14*np.sin(np.arange(len(z))*.48)
    s,inter=fit_affine_source(z,older_measured)
    state=xr.Dataset(dict(affine_slope=xr.DataArray(s),affine_intercept=xr.DataArray(inter)),
       attrs=dict(split="train",training_end=str(pd.Timestamp(prior.time.values[-1])),calibration_source_id=solo_id,
                  unit="mm/day",actual_original_prior_role="separate_earlier_instrument"))
    assert prior.time_bounds.values[-1,1]<solo.time_bounds.values[0,0]
    pars={"fitted_state":state}
    independent=replace(c,sources=(EcoDataBundle(solo),),parameters=pars)
    b=step("own_prior",PRIOR,["source:0"])
    only=run(independent,graph(b)).data.dataset
    assert float(abs(only[V]-solo[V]).max())>.5
    _safe_sealed(only,V)
    faked=state.assign_attrs(calibration_source_id=point.attrs["source_id"])
    sctx=replace(c,parameters={**c.parameters,"fitted_state":faked})
    match="Already calibrated distribution|second bias correction"
    with pytest.raises(ValueError,match=match):
        run(sctx,graph(a,step("next",PRIOR,["ratio"])))
    middle=step("neutral_units","units.harmonize",["ratio"],{"target_unit":"cm/day"})
    with pytest.raises(ValueError,match=match):
        run(sctx,graph(a,middle,step("next",PRIOR,["neutral_units"])))
    with pytest.raises(ValueError,match=match):
        run(replace(sctx,sources=(EcoDataBundle(detached),)),graph(b))
    change=float(np.max(abs((first[V].values*s+inter)[known]-point[V].values[known])))
    assert change>2. and raw_sha==_hashes(folder)
    print("REM50C8 "+json.dumps(dict(original_id="08-082",alternate=alt,
          A_new_station_days=int((~known).sum()),true_original_station_days_unchanged=int(known.sum()),
          B_separate_nontrivial_mm_per_day=float(abs(only[V]-solo[V]).max()),otherwise_original_gauge_max_change=change,
          number_of_qualified_earlier_days=len(prior.time),direct_bridge_reopened_held_guard=True,NC=True,registered=True)))


def _true_grid(var,time,time_bounds,alt,*,unit="mm/day"):
    t=np.arange(len(time))[:,None,None]
    y=np.arange(6)[None,:,None];x=np.arange(6)[None,None,:]
    lon,lat=np.arange(6)*.4-74.+alt,np.arange(6)*.4+33.+alt
    volume=8.+.21*t+.52*y+.88*x+.12*x*y + .61*np.sin(.15*t+.22*x*y)
    dims=("time","lat","lon")
    raw=xr.Dataset({var:(dims,volume,dict(units=unit,physical_variable="precipitation_amount",data_kind="continuous",
            physical_definition="daily water equivalent at verified original model centres",
            spatial_semantics="grid_estimate",temporal_semantics="accumulation",source_role="simulation")),
         "time_bounds":(("time","physical_bounds"),np.asarray(time_bounds.values))},
        coords=dict(time=time.copy(),lat=lat,lon=lon),
        attrs=dict(source_id=f"independent-native-forecast-grid-{alt}",source_role="forecast",crs="EPSG:4326",time_basis="UTC"))
    raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="days since 2000-01-01"
    return raw


def _controls(a_ctx,first,original_id,alt,mode):
    v=a_ctx.variable
    grid=_true_grid(v,first.time,first.time_bounds,alt,unit=first[v].attrs["units"])
    if mode==CUBIC:
        offset=np.array([.56,.92,1.33])
        target=xr.Dataset(coords=dict(lat=grid.lat.values[0]+offset,lon=grid.lon.values[0]+offset),attrs=dict(crs="EPSG:4326"))
    else:
        target=xr.Dataset(coords=dict(lat=grid.lat.values[0]+np.array([.2,1.,1.8]),
                                    lon=grid.lon.values[0]+np.array([.2,1.,1.8])),attrs=dict(crs="EPSG:4326"))
    p=dict(a_ctx.parameters,target_grid=target)
    jobs=replace(a_ctx,parameters=p)
    def ctrl(input_ds):
        return run(replace(jobs,sources=(EcoDataBundle(input_ds),)),graph(step("B",mode,["source:0"]))).data.dataset
    product=ctrl(grid)
    assert np.isfinite(product[v]).all() and np.ptp(product[v].isel(time=0).values)>1.
    changed=grid.copy(deep=True)
    changed[v].values[0]+=1.2
    b_delta=float(abs(ctrl(changed)[v]-product[v]).max())
    assert b_delta>1.
    _safe_sealed(product,v)
    second=step("B",mode,["A"])
    # An ordered genuine clock is not a spatial dimension. The existing
    # physical unit converter does not add samples, and a reloaded station
    # still contains only one site, even with a real independent target grid.
    guard="two-dimensional rectilinear grid|at least four source samples per axis"
    b_solo=step("B",mode,["source:0"])
    detached=_safe_sealed(first,v)
    with pytest.raises(ValueError,match=guard):
        run(replace(jobs,sources=(EcoDataBundle(detached),)),graph(b_solo))
    return jobs,second,guard,b_delta


@pytest.mark.parametrize("original_id,b",[("09-054",CUBIC),("09-059",MIN),("09-049",CUBIC)])
@pytest.mark.parametrize("alt",[0,1])
def test_C8_station_A_and_independent_grid_B_both_function_but_no_fake_raster(tmp_path,original_id,b,alt):
    folder=tmp_path/"inputs"
    if original_id=="09-049":
        c,point,_,_=_native_station_background(folder,SA,alt=bool(alt))
        sa=step("A",SA,["source:0","source:1"])
    else:
        folder.mkdir()
        point=_write(folder,"real-station.nc","real-own-rain-gauge",
                     "2023-03-03" if alt else "2024-02-17",47,station=True,right=bool(alt),
                     role="observations",link="real-own-rain-gauge",station_id="real-own-rain-gauge",holes=(4,12,26))
        c=AlgorithmContext((EcoDataBundle(point),),V,"continuous",model_constraints=dict(nonnegative=True))
        sa=step("A",LINEAR,["source:0"],{"max_gap_days":2})
    original_bytes=_hashes(folder)
    ap=run(c,graph(sa)).data.dataset
    assert ap[V].sizes["lat"]==ap[V].sizes["lon"]==1 and np.isfinite(ap[V]).all()
    used=np.isfinite(point[V].values)
    np.testing.assert_array_equal(ap[V].values[used],point[V].values[used])
    calibrated,bb,guard,num=_controls(c,ap,original_id,alt,b)
    with pytest.raises(ValueError,match=guard):
        run(calibrated,graph(sa,bb))
    with pytest.raises(ValueError,match=guard):
        run(calibrated,graph(sa,step("legal_unit","units.harmonize",["A"],{"target_unit":"cm/day"}),
                              step("B",b,["legal_unit"])))
    genuine_target=calibrated.parameters["target_grid"]
    from_geometry=replace(calibrated,sources=(*calibrated.sources,EcoDataBundle(genuine_target)))
    with pytest.raises(ValueError,match="one point axis|lat/lon|Point source|station|non-collinear"):
        run(from_geometry,graph(sa,step("geometry",PTG,["A",f"source:{len(calibrated.sources)}"],{"method":"linear"}),
                                 step("B",b,["geometry"])))
    assert original_bytes==_hashes(folder)
    print("REM50C8 "+json.dumps(dict(original_id=original_id,alternate=alt,A_station_filled=int((~used).sum()),
          original_station_cells_preserved=int(used.sum()),direct_units_bridge_reopened_refused=True,
          B_control_independent_real_6_by_6_grid_change=float(num),actual_UTC_readback=True,NC=True,registered=True)))


def test_C8_Extreme_single_point_never_supplies_independently_known_xarray_cubic_field(real_native_rain_alternatives):
    alt,app,held,hA,tA,hB,tB,cA,cB,each_A,each_B=real_native_rain_alternatives
    first=each_A[EXTREME]
    baseline=sha256(held[RAIN].values.tobytes()).hexdigest()
    opts={"target_unit":"cm"}
    a=step("A",EXTREME,["source:0"])
    ctx,b,guard,alone=_controls(cA,first,"09-064",alt,CUBIC)
    with pytest.raises(ValueError,match=guard):
        run(ctx,graph(a,b))
    with pytest.raises(ValueError,match=guard):
        run(ctx,graph(a,step("unit","units.harmonize",["A"],opts),step("B",CUBIC,["unit"])))
    genuine_target=ctx.parameters["target_grid"]
    from_geometry=replace(ctx,sources=(*ctx.sources,EcoDataBundle(genuine_target)))
    with pytest.raises(ValueError,match="one point axis|lat/lon|Point source|non-collinear"):
        run(from_geometry,graph(a,step("geometry",PTG,["A","source:1"],{"method":"linear"}),
                                 step("B",CUBIC,["geometry"])))
    assert sha256(held[RAIN].values.tobytes()).hexdigest()==baseline
    print("REM50C8 "+json.dumps(dict(original_id="09-064",alternate=alt,A_real_series_change=float(abs(first[RAIN]-app[RAIN]).max()),
          prior_independent_fit_pairs=len(hA.time),current_unlabeled_model_days=len(app.time),
          B_control_independent_real_6_by_6_grid_change=float(alone),direct_units_bridge_reopened_refused=True,
          holdout_sha_unchanged=True,NC=True,registered=True)))
