"""Scoped independently bound current PM models actually contribute to the average."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch048_exact_background_rf_edk import inputs,VAR
from test_batch024_prior_exact_spatial import backend_report

WEIGHT="fusion.primary_weighted_mean"
BACK="fusion.station_rf_background"
WEATHER="fusion.station_rf_weather"


def base():
    c,d,obs,_=inputs()
    peer=d.copy(deep=True).assign_attrs(source_id="distinct approved independent original PM model")
    y,x=np.indices(peer[VAR].shape)
    peer[VAR].values[:]=8.11+.311*y+.451*x+.033*x*y
    peer[VAR].attrs.update(source_role="simulation",temporal_semantics="instantaneous",spatial_semantics="grid_estimate")
    model=c.auxiliaries[0].copy(deep=True)
    model["humidity"]=(("lat","lon"),44.+.85*y+.401*x+.019*x*y,
                       dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous"))
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),auxiliaries=(model,),
              parameters={**c.parameters,"feature_groups":{"weather":["humidity"],"background":["background_pm"]}})
    return c,d,peer,obs


@pytest.mark.parametrize("which",[BACK,WEATHER])
def test_actual_rf_and_independent_original_current_peer_both_change_declared_mix(which):
    c,d,peer,obs=base()
    a=("A",which,["source:0"],{})
    b=("B",WEIGHT,["A","source:1"],{"primary_index":0,"primary_share":.72})
    plan=graph(a,b)
    before=run(c,graph(a)).data.dataset
    result=run(c,plan)
    x=result.data.dataset
    np.testing.assert_allclose(x[VAR],.72*before[VAR]+.28*peer[VAR],rtol=1e-13,atol=1e-13)
    receipt=backend_report(result,WEIGHT)
    assert receipt["verified_independent_RF_model_peer"] and not receipt["uncertainty_estimated"]
    shifted=obs.copy(deep=True);shifted.loc[8,"value"]+=.92
    A=run(replace(c,observations=shifted),plan).data.dataset
    assert float(abs(A[VAR]-x[VAR]).max())>.08
    altered=peer.copy(deep=True);altered[VAR].values[2,2]+=.72
    B=run(replace(c,sources=(c.sources[0],EcoDataBundle(altered))),plan).data.dataset
    diff=B[VAR]-x[VAR]
    assert np.count_nonzero(abs(diff.values)>1.e-10)==1
    assert diff.values[2,2]==pytest.approx(.28*.72)
    f,_=artifact(x,"independent-same-epoch-PM-blend.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as z:
        np.testing.assert_array_equal(x[VAR],z[VAR])
        assert z.time.values==d.time.values and "uncertainty" not in z


@pytest.mark.parametrize("fault",["same-geometry-model","same-weather-role","same-survey-role","held","held-label","wrong-epoch","different-support"])
def test_no_reused_fit_input_protected_data_or_moved_support(fault):
    c,d,peer,obs=base()
    if fault=="same-geometry-model":
        peer.attrs["source_id"]=d.attrs["source_id"].upper()
    if fault=="same-weather-role":
        peer.attrs["source_id"]=c.auxiliaries[0].attrs["source_id"].upper()
    if fault=="same-survey-role":
        peer.attrs["source_id"]=obs.attrs["source_id"].upper()
    if fault=="held":
        peer.attrs["split"]="acceptance"
    if fault=="held-label":
        peer=peer.assign(partition=("lat",["train"]*(peer.sizes["lat"]-1)+["held_out"]))
    if fault=="wrong-epoch":
        peer=peer.assign_coords(time=xr.DataArray(peer.time.values+np.timedelta64(17,"m"),attrs=dict(peer.time.attrs)))
    if fault=="different-support":
        peer=peer.assign(time_bounds=(("bounds",),[peer.time.values,peer.time.values+np.timedelta64(1,"h")]))
    a=("A",BACK,["source:0"],{})
    b=("B",WEIGHT,["A","source:1"],{"primary_index":0,"primary_share":.72})
    with pytest.raises(ValueError,match="Verified RF weighting needs"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(peer))),graph(a,b))
