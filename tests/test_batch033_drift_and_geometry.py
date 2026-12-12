"""Numeric drift, geometry-only uses and actual conditioned-snapshot controls."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch019_edk_already_selected_time import freeze
from test_pressure_level_consumers import P,TIME,pnode
from test_selected_kriging_level_consumers import base,O3

EDK="fusion.kriging_edk";SC="bias.xsdba_scaling";DQM="bias.xsdba_dqm"
EQM="bias.xsdba_eqm";QDM="bias.xsdba_qdm";RATIO="bias.prior_series_ratio"


def physically_earlier(reference,n=120):
    time=pd.date_range("2022-03-01",periods=n,freq="h")
    x,y=np.meshgrid(reference.lon,reference.lat)
    j=np.arange(n)[:,None,None]
    h=xr.DataArray(3.2+.015*j+.42*x+.64*y+.32*np.sin(.139*j),dims=("time","lat","lon"),
        coords=dict(time=time,lat=reference.lat,lon=reference.lon),attrs={**reference.x.attrs,"split":"train"})
    obs=h.copy(data=4.8+.012*j+.51*x+.69*y+.43*np.sin(.154*j+.31)).assign_attrs(dict(h.attrs,source_role="measured",
         source_id="separate-previously-measured-native-centres"))
    return h,obs


def test_090_actual_prior_scaling_values_reach_true_measured_external_drift():
    pre,profile=freeze()
    # This is one real modeled instantaneous layer at the requested UTC. The
    # observed station values are wholly different data for external drift.
    physical=profile.interp(pressure=P).drop_vars("pressure",errors="ignore")
    physical.x.attrs["physical_definition"]=f"Atmospheric x at the specified modeled pressure surface {P} hPa"
    d=physical.expand_dims(time=[TIME]).assign_attrs(source_id="native-modeled-drift-to-scale",time_basis="UTC")
    h,o=physically_earlier(d)
    context=replace(pre,sources=(EcoDataBundle(d),),parameters=dict(pre.parameters,
        training_reference=o,historical_simulation=h,nquantiles=10,calibration_source_id=d.attrs["source_id"],
        minimum_drift_cv_r2=.05,bounded_variogram_fit=True))
    A=("scaling",SC,["source:0"],{})
    B=("drift",EDK,["scaling"],{})
    parent=run(context,graph(A)).data.dataset
    final=run(context,graph(A,B))
    out=final.data.dataset
    perturb=d.copy(deep=True);perturb.x.values[0,3,3]+=.76
    changed=run(replace(context,sources=(EcoDataBundle(perturb),)),graph(A,B)).data.dataset
    assert abs(changed.x-out.x).max().item()>.08
    alternative=pre.observations.copy(deep=True);alternative["value"]+=.43
    gauge=run(replace(context,observations=alternative),graph(A,B)).data.dataset
    assert abs(gauge.x-out.x).max().item()>.15
    assert np.isfinite(out.x).all()
    # Frozen generic EDK omits time on a non-pressure-based route; note this
    # in review rather than adding a fabricated timestamp to its artifact.
    netcdf(out,"x")


@pytest.mark.parametrize("B",[RATIO,DQM])
def test_044_074_true_independent_pressure_edk_only_one_application_epoch(B):
    c,_=freeze()
    ds=c.sources[0].dataset.assign_attrs(source_id="native-unadjusted-pressure-drift-033")
    c=replace(c,sources=(EcoDataBundle(ds),))
    p=pnode(id="p")
    a=dict(id="edk",algorithm=EDK,parents=["p"],parameters={})
    plan=dict(nodes=[p,a],output="edk")
    final=run(c,plan).data.dataset
    assert final.time.dims==() and final.pressure.dims==()
    assert hasattr(final,"x") and np.isfinite(final.x).all() and final.time.values==TIME
    measured=c.observations.copy(deep=True);measured["value"]+=.71
    alt=run(replace(c,observations=measured),plan).data.dataset
    assert np.max(abs(alt.x-final.x)).item()>.4
    h,ref=physically_earlier(final)
    # Earlier simulated and independently measured genuine dates outlined on
    # the same rendered positions cannot fabricate current live time. A
    # scalar selected pressure is still a geometric covariate, not a time.
    last=dict(id="bad",algorithm=B,parents=["edk"],parameters={})
    failing=dict(nodes=[p,a,last],output="bad")
    if B==RATIO:
        fit=xr.Dataset(dict(mean_ratio=xr.DataArray(float(ref.sum()/h.sum()))),
            attrs=dict(calibration_source_id=final.attrs.get("source_id"),training_end=str(h.time.values[-1]),unit="1"))
        params=dict(c.parameters,fitted_state=fit)
        pattern="scalar interpolated snapshot|Already calibrated"
    else:
        params=dict(c.parameters,historical_simulation=h,training_reference=ref,
                calibration_source_id=ds.attrs["source_id"],nquantiles=10)
        pattern="scalar UTC snapshot|does not describe"
    with pytest.raises(ValueError,match=pattern):
        run(replace(c,parameters=params),failing)
    netcdf(final,"x")


@pytest.mark.parametrize("a_method,b_method",[(EQM,"station.metpy_natural_neighbor"),(QDM,O3)])
def test_015_050_real_station_solution_has_no_a_numeric_value_dependency(a_method,b_method):
    c,measure=base()
    stamp=c.sources[0].dataset.time.values
    raw=c.sources[0].dataset
    time=pd.date_range(pd.Timestamp(stamp)-pd.Timedelta(hours=7),periods=16,freq="h")
    j=np.arange(len(time),dtype=float)
    y,x=np.meshgrid(raw.lat,raw.lon,indexing="ij")
    values=4.4+.12*j[:,None,None]+.31*y+.61*x+.17*np.sin(.17*j[:,None,None]+.13*y)
    d=xr.Dataset({"x":(("time","lat","lon"),values,{**raw.x.attrs,"time_basis":"UTC"})},
       coords=dict(time=time,lat=raw.lat,lon=raw.lon),attrs=dict(
           source_id="same-modeled-original-grouped-station",crs="EPSG:4326",time_basis="UTC"))
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    h,o=physically_earlier(d)
    A=("correct",a_method,["source:0"],dict(nquantiles=10))
    select=("exact","bridge.select_time",["correct"],dict(timestamps=[str(stamp)]))
    B=("station",b_method,["exact"],{})
    c=replace(c,sources=(EcoDataBundle(d),),parameters=dict(c.parameters,historical_simulation=h,training_reference=o,
                                                          calibration_source_id=d.attrs["source_id"]))
    original=run(c,graph(A,select)).data.dataset
    new=d.copy(deep=True);new.x.values[7,1,1]+=.69
    shifted=replace(c,sources=(EcoDataBundle(new),))
    upstream=run(shifted,graph(A,select)).data.dataset
    assert np.max(abs(upstream.x-original.x)).item()>.45
    final=run(c,graph(A,select,B)).data.dataset
    after=run(shifted,graph(A,select,B)).data.dataset
    np.testing.assert_array_equal(after.x,final.x)
    m=measure.copy();m["value"]+=.67
    changed=run(replace(c,observations=m),graph(A,select,B)).data.dataset
    assert np.max(abs(changed.x-final.x)).item()>.5
    netcdf(final,"x")
