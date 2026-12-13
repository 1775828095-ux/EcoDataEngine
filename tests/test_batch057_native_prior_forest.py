"""Strictly earlier calibration may feed one real same-UTC independently measured RF."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR
from test_raster_pchip_scoped_interval import ctx

def _observed_stations(d, suffix):
    y,x=(q.ravel() for q in np.indices(d[VAR].shape[-2:]))
    frame=pd.DataFrame(dict(station_id=[f"{suffix}-real-S{k}" for k in range(len(y))],
        latitude=d.lat.values[y],longitude=d.lon.values[x],
        value=282.3+.32*y+.53*x+.04*x*y+.44*np.sin(.45*x),
        time=pd.Timestamp(np.atleast_1d(d.time.values)[0]).tz_localize("UTC"),unit="K",
        split="train",qc_flag="VALID",variable="air_temperature"))
    frame.attrs.update(source_id="independent-native-measured-stations-"+suffix,source_role="measured",
                       crs="EPSG:4326",temporal_semantics="instantaneous",time_basis="UTC")
    return frame


def specimen(case):
    a=physical_grid("2025-07-01T08",1 if case==42 else 12,instantaneous=True)
    h=physical_grid("2022-04-01T08",96,instantaneous=True)
    r=physical_grid("2022-04-01T08",96,instantaneous=True,reference=True)
    for ds in (a,h,r):
        ds[VAR].attrs.update(crs="EPSG:4326",spatial_semantics="grid_estimate",
          source_role=ds.attrs["source_role"],source_id=ds.attrs["source_id"],time_basis="UTC")
        ds.time.attrs.update(time_basis="UTC",timezone="UTC")
    stamp_index=0 if case==42 else 4
    o=_observed_stations(a.isel(time=stamp_index,drop=False),suffix="B57-real-original-current")
    y,x=np.indices(a[VAR].shape[-2:]); stamp=a.time.isel(time=stamp_index,drop=False)
    cov=xr.Dataset({"humidity":(("lat","lon"),.4+.03*y+.041*np.cos(1.2*x+.9*y),
                 dict(units="1",physical_variable="relative_humidity",temporal_semantics="instantaneous"))},
                coords=dict(lat=a.lat,lon=a.lon,time=stamp),attrs=dict(crs="EPSG:4326",
                     source_id="B57-original-independent-RF-weather",time_basis="UTC"))
    p=dict(calibration_source_id=a.attrs["source_id"],historical_simulation=h[VAR].assign_attrs(split="train"),
         training_reference=r[VAR].assign_attrs(split="train"),observation_crs="EPSG:4326")
    rf="fusion.station_rf_joint" if case==42 else "fusion.station_rf_background"
    prior="bias.xsdba_scaling" if case==42 else "bias.xsdba_qdm"
    if case==42:p["feature_groups"]={"weather":["humidity"]}
    c=replace(ctx(a),target_lat=tuple(a.lat.values),target_lon=tuple(a.lon.values),parameters=p,
              observations=o,auxiliaries=(cov,) if case==42 else ())
    nodeA=("A",prior,["source:0"],{"nquantiles":10});nodeB=("B",rf,["A" if case==42 else "actual"],{})
    flow=(nodeA,nodeB) if case==42 else (nodeA,("actual","bridge.select_time",["A"],dict(timestamps=[str(stamp.values)])),nodeB)
    return c,a,h,r,o,flow

@pytest.mark.parametrize("case",[42,78])
def test_registered_RF_consumes_actual_prior_output_and_independent_current_stations(case):
    c,a,h,r,o,nodes=specimen(case)
    A,B=nodes[0],nodes[-1]
    k=0 if case==42 else 4
    g=graph(*nodes);exact=run(c,g);z=exact.data.dataset
    assert backend_report(exact,A[1])["verified_native_prior_before_station_forest"]
    assert (backend_report(exact,B[1]).get("actual_upstream_background_model")
            or backend_report(exact,B[1]).get("model_feature_parent"))==A[1]
    assert z.time.ndim==0 and z.time.values==a.time.values[k]
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate" and z[VAR].attrs["source_role"]=="model_estimate"
    q=a.copy(deep=True);q[VAR].values[k,2:5,1:4]+=4.6
    am=run(replace(c,sources=(EcoDataBundle(q),)),g).data.dataset
    b=o.copy(deep=True);b.loc[5:15,"value"]+=.95
    bm=run(replace(c,observations=b),g).data.dataset
    early=c.parameters["training_reference"].copy(deep=True);early.values[:,2:5,1:4]+=2.8
    er=run(replace(c,parameters=dict(c.parameters,training_reference=early)),g).data.dataset
    ds=[float(abs(w[VAR]-z[VAR]).max()) for w in (am,bm,er)]
    assert min(ds)>.05
    netcdf(z,VAR)
    print("B57_HISTORY "+json.dumps(dict(case=case,verdict="N",real_earlier_independent_pairs=len(h.time),
          A_current_original_only_K=ds[0],B_current_independent_stations_only_K=ds[1],
          A_earlier_own_independent_measured_only_K=ds[2],actual_original_UTC=str(z.time.values),NC=True)))


@pytest.mark.parametrize("case",[42,78])
@pytest.mark.parametrize("bad,why",[("held","protected"),("wrong_dates","pair and end strictly before"),
    ("reused_prior","separately identified"),("wrong_native_grid","same matching|matching independent")])
def test_rejects_protected_or_invalid_archives_before_any_xsdba_training(case,bad,why,monkeypatch):
    c,d,h,r,_,nodes=specimen(case);o=c.parameters["training_reference"];m=c.parameters["historical_simulation"]
    if bad=="held":o=o.assign_coords(partition=("time",["acceptance"]+["train"]*(len(o.time)-1)))
    if bad=="wrong_dates":o=o.assign_coords(time=o.time+np.timedelta64(10,"m"))
    if bad=="reused_prior":o=o.assign_attrs(source_id=c.observations.attrs["source_id"])
    if bad=="wrong_native_grid":o=o.assign_coords(lat=o.lat+.0005)
    def forbidden(*args,**kwargs):raise AssertionError("invalid archive reached the actual xsdba fitting worker")
    monkeypatch.setattr("ecodata.algorithms.open_source_bias._run_xsdba_isolated",forbidden)
    with pytest.raises(ValueError,match=why):run(replace(c,parameters=dict(c.parameters,
                              training_reference=o,historical_simulation=m)),graph(*nodes))
