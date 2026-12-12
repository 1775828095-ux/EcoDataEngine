"""Native area-supported QP and genuinely matched earlier calibrated fields."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run, area_pair, AREAL
from test_qp_explicit_station_time_bounds import V,U,PHYS,Y,X,QP

EQM="bias.xsdba_eqm";QDM="bias.xsdba_qdm"; RATIO="bias.prior_series_ratio"

def qp_case(start,n,small=0.):
    time=pd.date_range(start,periods=n,freq="3h").to_numpy()
    bounds=np.column_stack([time,time+np.timedelta64(3,"h")])
    k=np.arange(n,dtype=float)
    conc=4.75+.028*k[:,None,None]+.29*np.sin(k[:,None,None]*.21)+np.array([[.18,.72],[.55,1.02]])
    conc[3,0,0]+=small
    attrs=dict(units=U,physical_variable=PHYS,data_kind="continuous",time_basis="UTC",temporal_semantics="interval_mean",
               spatial_semantics="cell_mean",physical_definition="true 3-hour areal mean of surface aerosol concentration")
    coarse=xr.Dataset({V:(("time","lat","lon"),conc,attrs),"time_bounds":(("time","edges"),bounds)},
        coords=dict(time=time,lat=(Y[::2]+Y[1::2])/2,lon=(X[::2]+X[1::2])/2),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="constant-native-physical-support-coarse-model"))
    coarse.time.attrs.update(time_basis="UTC",timezone="UTC",bounds="time_bounds")
    coarse.time.encoding["units"]=coarse.time_bounds.encoding["units"]="minutes since 2000-01-01"
    points=[]
    for j,(start,stop) in enumerate(bounds):
        for i,(y,x) in enumerate(zip(Y[[0,0,2,3]],X[[0,3,1,2]])):
            points.append(dict(time=f"{np.datetime_as_string(start,unit='s')}Z",interval_start=start,interval_end=stop,
                station_id=f"genuine-independent-fine-grid-QP-sensor-{i}",latitude=y,longitude=x,
                value=4.91+.038*j+.27*np.sin(j*.16+i*.03)+.15*i,variable=PHYS,unit=U,split="train",
                qc_flag="VALID",source_role="measured"))
    observations=pd.DataFrame(points)
    observations.attrs.update(time_basis="UTC",source_role="measured",temporal_semantics="interval_mean",
                              source_id="native-QP-observation-network")
    return AlgorithmContext((EcoDataBundle(coarse),),V,"continuous",tuple(Y),tuple(X),observations=observations,
                            model_constraints={"unit":U,"nonnegative":True})

def measured_at_fine(h):
    t=np.arange(len(h.time))[:,None,None]; y,x=np.indices((4,4))
    independent=h.copy(deep=True).assign_attrs(source_id="independent-earlier-true-fine-support-instrument",source_role="measured")
    # True synthetic piecewise-constant support on each fine cell; independent
    # of the computational coarse projection or fitted QP observations.
    independent[V].values[:]=(6.07+.045*t+.26*np.cos(.18*t)+.09*y+.13*x)
    return independent


@pytest.mark.parametrize("B",[EQM,QDM])
def test_009_029_true_same_past_qp_feeds_official_quantile_but_does_not_guarantee_final_area(B):
    a=("projection",QP,["source:0"],{})
    b=("adjust",B,["projection"],dict(nquantiles=10))
    hist=run(qp_case("2022-03-01T00:00",48),graph(a)).data.dataset
    measured=measured_at_fine(hist)
    c=qp_case("2025-07-01T00:00",16)
    raw=c.sources[0].dataset
    parent=run(c,graph(a)).data.dataset
    assert np.array_equal(hist.time_bounds,measured.time_bounds)
    assert hist.time.values[-1]<parent.time.values[0] and hist.attrs["source_id"]!=measured.attrs["source_id"]
    p=dict(training_reference=measured[V].assign_attrs(split="train"),
           historical_simulation=hist[V].assign_attrs(split="train"),calibration_source_id=parent.attrs["source_id"])
    c=replace(c,parameters=p)
    result=run(c,graph(a,b)).data.dataset
    assert result.attrs["bias_adjustment_applied"]==B and np.isfinite(result[V]).all()
    independent=run(replace(c,sources=(EcoDataBundle(parent),)),graph(("adjust",B,["source:0"],dict(nquantiles=10)))).data.dataset
    np.testing.assert_allclose(result[V],independent[V],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(result.time_bounds,parent.time_bounds)
    variable=qp_case("2025-07-01T00:00",16,.49)
    newer=run(replace(c,sources=variable.sources),graph(a,b)).data.dataset
    assert np.max(abs((newer[V]-result[V]).values[3]))>.11
    # The first runtime’s hard coarse constraint is scientific support. A
    # subsequent unqualified bias correction is not itself such a constraint.
    mean=lambda z:z[V].values.reshape(16,2,2,2,2).mean((2,4))
    np.testing.assert_allclose(mean(parent),raw[V],rtol=0,atol=1e-5)
    assert np.max(abs(mean(result)-raw[V].values))>.25
    netcdf(result,V)


def test_095_real_prior_ratio_as_actual_qp_coarse_number_and_earlier_native_fit():
    c=qp_case("2025-07-01",16)
    old=qp_case("2022-03-01",64).sources[0].dataset
    z=np.arange(len(old.time))[:,None,None]; y,x=np.indices((2,2))
    measured=old.copy(deep=True).assign_attrs(source_id="earlier-independent-AOD-footprints",
        source_role="measured")
    measured[V].values[:]=5.32+.042*z+.61*x+.45*y+.17*np.cos(z*.22)
    raw=c.sources[0].dataset
    assert old.attrs["source_id"]==raw.attrs["source_id"]!=measured.attrs["source_id"]
    assert np.array_equal(measured.time_bounds,old.time_bounds) and old.time.values[-1]<raw.time.values[0]
    q=float(measured[V].sum()/old[V].sum())
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(q)),attrs=dict(calibration_source_id=raw.attrs["source_id"],
             training_end=str(old.time.values[-1]),unit=U))
    c=replace(c,parameters=dict(fitted_state=state))
    a=("ratio",RATIO,["source:0"],{})
    b=("qp",QP,["ratio"],{})
    result=run(c,graph(a,b)).data.dataset
    avg=lambda d:d[V].values.reshape(len(raw.time),2,2,2,2).mean((2,4))
    np.testing.assert_allclose(avg(result),raw[V].values*q,rtol=0,atol=1e-5)
    changed=run(replace(c,sources=qp_case("2025-07-01",16,.47).sources),graph(a,b)).data.dataset
    assert (avg(changed)-avg(result))[3,0,0]==pytest.approx(.47*q,abs=1e-5)
    stations=c.observations.copy();stations.loc[stations.index[7],"value"]+=1.19
    measurements=run(replace(c,observations=stations),graph(a,b)).data.dataset
    assert np.max(abs(measurements[V]-result[V])).item()>.1
    np.testing.assert_allclose(avg(measurements),avg(result),rtol=0,atol=1e-5)
    np.testing.assert_array_equal(result.time_bounds,raw.time_bounds)
    netcdf(result,V)


def test_080_actual_fixed_ratio_and_true_idw_centre_response_not_areal():
    current,old,ref,_=area_pair()
    current=current.isel(time=[3])
    factor=float(ref[AREAL].sum()/old[AREAL].sum())
    factor_state=xr.Dataset(dict(mean_ratio=xr.DataArray(factor)),attrs=dict(
        calibration_source_id=current.attrs["source_id"],training_end=str(old.time.values[-1]),unit="mm/day"))
    assert current.time.values[0]>old.time.values[-1] and old.attrs["source_id"]!=ref.attrs["source_id"]
    lat=tuple((current.lat.values[:-1]+current.lat.values[1:])/2)
    lon=tuple((current.lon.values[:-1]+current.lon.values[1:])/2)
    c=AlgorithmContext((EcoDataBundle(current),),AREAL,"continuous",lat,lon,model_constraints=dict(unit="mm/day"),
        parameters=dict(fitted_state=factor_state))
    A=("ratio",RATIO,["source:0"],{})
    B=("idw","raster_task.fusion.idw",["ratio"],{})
    p=run(c,graph(A)).data.dataset
    got=run(c,graph(A,B)).data.dataset
    np.testing.assert_allclose(p[AREAL],current[AREAL]*factor,rtol=0,atol=1e-12)
    direct=run(replace(c,sources=(EcoDataBundle(p),)),graph(("idw",B[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(got[AREAL],direct[AREAL],rtol=0,atol=1e-10)
    assert got[AREAL].attrs["spatial_semantics"]=="grid_estimate"
    assert got.time.dims==() and got.time.values==current.time.values[0]
    np.testing.assert_array_equal(got.time_bounds,current.time_bounds.values[0])
    alt=current.copy(deep=True);alt[AREAL].values[0,1,1]+=.64
    moved=run(replace(c,sources=(EcoDataBundle(alt),)),graph(A,B)).data.dataset
    assert np.max(abs(moved[AREAL]-got[AREAL])).item()>.12
    netcdf(got,AREAL)
