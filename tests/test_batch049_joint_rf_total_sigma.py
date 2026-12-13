"""Actual current fit and earlier offline validation receive separate uncertainty roles."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.joint_rf_total_uncertainty import JOINT_RF as A
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V

W="fusion.uncertainty_weighted"
RA=("actual_RF",A,["source:0"],{})
WB=("independent_weighted",W,[RA[0],"source:1"],{})


def setup():
    c,field,obs,cov,_=rf()
    cov=cov.copy(deep=True)
    cov.wind.attrs["physical_variable"]="wind_speed"
    cov.temperature.attrs["physical_variable"]="air_temperature"
    params={**c.parameters,"feature_groups":{"joint":["wind","temperature"]}}
    c=replace(c,parameters=params,auxiliaries=(cov,))
    r=run(c,graph(RA))
    f=backend_report(r,A)["uncertainty_recipe_fingerprint"]
    actual=r.data.dataset
    t=pd.Timestamp(field.time.values)
    # Independent same-support earlier truth records; run the actual unchanged
    # joint-fit recipe on six earlier native calibration epochs before computing
    # the prediction-error sample SD at each fixed grid centre.
    yy,xx=np.indices(field[V].shape)
    rng=np.random.default_rng(940692)
    history=pd.date_range(t-pd.Timedelta(days=33),periods=6,freq="3D")
    error=[]
    for i,when in enumerate(history):
        rr=field.assign_coords(time=xr.DataArray(when,attrs=field.time.attrs)).copy(deep=True)
        tt=obs.copy(deep=True);tt.time=when;tt.value+=.44*np.sin(i*.63)+rng.normal(0,.23,len(tt))
        aux=cov.assign_coords(time=xr.DataArray(when,attrs=cov.time.attrs))
        fitting=run(replace(c,sources=(EcoDataBundle(rr),),observations=tt,auxiliaries=(aux,)),graph(RA))
        assert backend_report(fitting,A)["uncertainty_recipe_fingerprint"]==f
        independent_truth=field[V].values+.26*yy-.152*xx+.45*np.sin(i*.78)+rng.normal(0,.14,yy.shape)
        error.append(fitting.data.dataset[V].values-independent_truth)
    sd=np.std(np.stack(error),axis=0,ddof=1)
    assert min(sd.ravel())>.03
    side=actual.rename({V:"uncertainty"}).copy(deep=True)
    side.uncertainty.values[:]=sd
    side.uncertainty.attrs.update(uncertainty_kind="standard_deviation")
    side.attrs.update(ecodata_resource_role="output_uncertainty",ecodata_resource_for=field.attrs["source_id"],
        ecodata_resource_variable=V,uncertainty_for_algorithm=A,uncertainty_method="independent earlier same-centre evaluations",
        ecodata_resource_provenance="independent_calibration",source_id="archived joint RF error study",
        calibration_reference_source_id="separate original earlier same-grid measurement study",calibration_reference_role="measured",
        calibration_end=str(history[-1]),uncertainty_recipe_fingerprint=f)
    peer=field.copy(deep=True).assign_attrs(source_id="independent complementary regional predictive source")
    peer[V].values[:]+=.24+.03*yy*xx
    peer["uncertainty"]=(peer[V].dims,.47+.008*yy+.015*xx,dict(units=field[V].attrs["units"],uncertainty_kind="standard_deviation"))
    c=replace(c,sources=(c.sources[0],EcoDataBundle(peer)),parameters={**params,"workflow_uncertainty_candidates":[side]})
    return c,actual,side,f


@pytest.fixture(scope="module")
def actual_inputs():
    return setup()


def test_actual_joint_RF_current_numerics_use_independent_same_recipe_earlier_sd(actual_inputs):
    c,actual,side,f=actual_inputs
    peer=c.sources[1].dataset
    out=run(c,graph(RA,WB)).data.dataset
    a,b=side.uncertainty**-2,peer.uncertainty**-2
    np.testing.assert_allclose(out[V],(actual[V]*a+peer[V]*b)/(a+b),atol=1e-10)
    moved=c.observations.copy(deep=True);moved.value+=.68
    aa=run(replace(c,observations=moved),graph(RA,WB)).data.dataset
    independent=peer.copy(deep=True);independent[V].values[:]+=.53
    bb=run(replace(c,sources=(c.sources[0],EcoDataBundle(independent))),graph(RA,WB)).data.dataset
    assert float(abs(out[V]-aa[V]).max())>.1 and float(abs(out[V]-bb[V]).max())>.04
    f,_=artifact(out,"joint-RF-independent-total-sigma.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        for name in (V,"time","uncertainty"):
            np.testing.assert_array_equal(nc[name],out[name])


def test_detached_reused_and_wrong_joint_RF_scientific_error_scope_rejected(actual_inputs):
    c,actual,side,f=actual_inputs
    invalid=[
        (side.assign_attrs(uncertainty_recipe_fingerprint="0"*64),"actual recipe fingerprint"),
        (side.assign_attrs(ecodata_resource_provenance="propagated"),"separately calibrated total error"),
        (side.assign_attrs(calibration_end=str(pd.Timestamp(actual.time.values)+pd.Timedelta(hours=1))),"must precede"),
        (side.assign_attrs(calibration_reference_source_id=c.observations.attrs["source_id"]),"not an original fit contributor"),
        (side.assign_attrs(calibration_reference_role="model_estimate"),"earlier measured error reference")]
    for wrong,expected in invalid:
        with pytest.raises(ValueError,match=expected):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":[wrong]}),graph(RA,WB))
    old_recipe={**c.parameters,"feature_groups":{"joint":["temperature","wind"]}}
    with pytest.raises(ValueError,match="actual recipe fingerprint"):
        run(replace(c,parameters=old_recipe),graph(RA,WB))
    reuse=c.sources[1].dataset.assign_attrs(source_id=c.observations.attrs["source_id"].upper())
    with pytest.raises(ValueError,match="cannot be counted twice"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(reuse))),graph(RA,WB))
    with pytest.raises(ValueError,match="not a detached archive"):
        run(replace(c,sources=(EcoDataBundle(actual),c.sources[1])),
            graph(("weight",W,["source:0","source:1"],{})))
