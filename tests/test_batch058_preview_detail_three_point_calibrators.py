"""Exact original Detail UTC values, before three independently tested station consumers."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.gp_observation_interpolation_parent import RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR, log
from test_batch049_root_detail_and_range_cases import change_one
from test_batch057_native_detail_weather_forest import inputs

GP="fusion.gp_residual"
AFF="bias.station_affine"
JOINT="fusion.station_rf_joint"


def case(method):
    c,d,epoch,a,s,_=inputs()
    raw=c.observations
    raw.attrs.update(temporal_semantics="instantaneous",time_basis="UTC")
    z=c.sources[0].dataset
    c=replace(c,target_lat=tuple(z.lat.values),target_lon=tuple(z.lon.values))
    p={**c.parameters,"gp_length_scale_m":13750.0,"gp_signal_std":1.15,"gp_noise_std":.14}
    if method==GP: p[RESOURCE]=raw
    if method==AFF: p["calibration_observations"]=raw
    if method!=JOINT: c=replace(c,auxiliaries=(),observations=None)
    b=("downstream",method,[s[0]],{})
    return replace(c,parameters=p),d,epoch,raw,a,s,b


def use_measured(c,method,raw):
    if method==JOINT:return replace(c,observations=raw)
    return replace(c,parameters={**c.parameters,(RESOURCE if method==GP else "calibration_observations"):raw})


@pytest.mark.parametrize(("i","method"),[(23,GP),(49,AFF),(94,JOINT)])
def test_live_selected_detail_is_actual_numeric_predictor_never_area_or_observation(i,method):
    c,d,epoch,raw,a,s,b=case(method)
    main=run(c,graph(a,s,b)); z=main.data.dataset
    f=z[VAR]; r=backend_report(main,method)
    assert f.attrs["spatial_semantics"]=="grid_estimate"
    assert f.attrs["source_role"]=="model_estimate"
    assert r["selected_live_detail_trained_on_distinct_original_same_utc_surface"] is True
    assert r["selected_live_detail_input_support"]=="cell_mean"
    np.testing.assert_array_equal(z.time.values,epoch)
    changed=run(change_one(c,d),graph(a,s,b)).data.dataset
    da=float(abs(z[VAR]-changed[VAR]).max())
    other=raw.copy(deep=True);other.loc[5:13,"value"]+=.77
    changed=run(use_measured(c,method,other),graph(a,s,b)).data.dataset
    db=float(abs(z[VAR]-changed[VAR]).max())
    assert min(da,db)>.04,(da,db)
    parent=run(c,graph(a,s)).data.dataset
    if method==GP:
        np.testing.assert_allclose(z.background_value.values,parent[VAR].squeeze().values,rtol=0,atol=1e-10)
        assert "excludes background" in z.residual_gp_std.attrs["uncertainty_scope"]
    if method==AFF:
        np.testing.assert_allclose(z[VAR],r["slope"]*parent[VAR].squeeze()+r["intercept"],rtol=0,atol=1e-10)
    netcdf(z,VAR)
    log(case=i,batch=58,unofficial_preview=True, UTC=str(z.time.values),A_only_K=da,B_independent_measured_K=db,NC=True)


@pytest.mark.parametrize("method",[GP,AFF,JOINT])
@pytest.mark.parametrize(("fault","reason"),[("time","same exact UTC"),("held","independent"),
    ("reused","independent"),("pressure","independent"),("detached","actual live selected Detail")])
def test_picture_or_non_independent_old_or_protected_point_data_cannot_establish_chain(method,fault,reason):
    c,d,epoch,raw,a,s,b=case(method)
    other=raw.copy(deep=True)
    if fault=="time":other["time"]+=pd.Timedelta(minutes=21)
    if fault=="held":other.loc[7,"split"]="acceptance"
    if fault=="reused":other.attrs["source_id"]=c.parameters["reconstruction"].coarse.attrs["source_id"]
    if fault=="pressure":other["pressure"]=925.
    c=use_measured(c,method,other)
    flow=graph(a,s,b)
    if fault=="detached":
        p=run(c,graph(a,s)).data.dataset
        c=replace(c,sources=(EcoDataBundle(p),))
        flow=graph((b[0],b[1],["source:0"],{}))
    with pytest.raises(ValueError,match=reason):
        run(c,flow)
