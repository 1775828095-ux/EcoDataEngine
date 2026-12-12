"""Live Background RF is GP input; A's observed fit is not B's observations."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.gp_observation_interpolation_parent import RESOURCE
from ecodata.algorithms.station_rf_edk_epoch import RESOURCE as EDK
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log
from test_batch048_exact_background_rf_edk import RA, VAR, inputs

B=("actual_gp","fusion.gp_residual",[RA[0]],{})


def scene():
    c,d,a,b=inputs()
    p={k:v for k,v in c.parameters.items() if k!=EDK}
    p.update(gp_length_scale_m=13000.0,gp_signal_std=1.13,gp_noise_std=.19)
    c=replace(c,parameters={**p,RESOURCE:b})
    return c,d,a,b,p


def test_actual_rf_output_drives_gp_with_independent_original_same_utc_pm():
    c,d,a,b,p=scene()
    flow=graph(RA,B)
    actual=run(c,flow)
    z=actual.data.dataset
    trace=backend_report(actual,B[1])
    assert trace["independently_measured_interpolation_parent"]==RA[1]
    assert trace["disjoint_original_surface_fit"]
    assert z[VAR].attrs["source_role"]=="model_estimate"
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert "excludes background" in z.residual_gp_std.attrs["uncertainty_scope"]
    pre=run(c,graph(RA)).data.dataset
    np.testing.assert_allclose(z.background_value,pre[VAR],rtol=0,atol=1e-10)
    np.testing.assert_allclose(z[VAR],z.background_value+z.residual_correction,rtol=0,atol=1e-10)
    aa=a.copy(deep=True);aa.loc[5:13,"value"]+=1.35
    bb=b.copy(deep=True);bb.loc[9,"value"]+=.62
    za=run(replace(c,observations=aa),flow).data.dataset
    zb=run(replace(c,parameters={**p,RESOURCE:bb}),flow).data.dataset
    da,db=float(abs(z[VAR]-za[VAR]).max()),float(abs(z[VAR]-zb[VAR]).max())
    assert min(da,db)>.07
    np.testing.assert_array_equal(z.time,d.time)
    netcdf(z,VAR)
    log(case=95,batch=58,unofficial_preview=True,UTC=str(z.time.values),A_only_pm=da,independent_B_measured_pm=db,NC=True)


@pytest.mark.parametrize(("fault","reason"),[
    ("wrong_epoch","exact independent measured epoch"),("same_network","must be disjoint"),
    ("same_station","must be disjoint"),("same_location","must be disjoint"),
    ("held","protected"),("measured_at_height","surface stations"),
    ("missing","separate original measured"),("detached","actual live surface station fit")])
def test_gp_does_not_reuse_a_training_or_accept_invalid_independent_stations(fault,reason):
    c,d,a,b,p=scene()
    q=b.copy(deep=True)
    if fault=="wrong_epoch": q["time"]+=pd.Timedelta(minutes=29)
    if fault=="same_network": q.attrs["source_id"]=a.attrs["source_id"].upper()
    if fault=="same_station": q.loc[3,"station_id"]=a.station_id.iloc[6].upper()
    if fault=="same_location": q.loc[3,["longitude","latitude"]]=a.loc[6,["longitude","latitude"]].to_numpy()
    if fault=="held": q.loc[7,"split"]="acceptance"
    if fault=="measured_at_height": q["height"]=250.
    c=replace(c,parameters=p if fault=="missing" else {**p,RESOURCE:q})
    if fault=="detached":
        z=run(c,graph(RA)).data.dataset
        c=replace(c,sources=(EcoDataBundle(z),),auxiliaries=())
        with pytest.raises(ValueError,match=reason):
            run(c,graph((B[0],B[1],["source:0"],{})))
        return
    with pytest.raises(ValueError,match=reason):
        run(c,graph(RA,B))
