"""Real typed model repair is an actual joint predictor, not site truth."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf, V, T

A="fusion.series_missing_fallback"
B="fusion.station_rf_joint"
aa=("A",A,["source:0","source:1"],dict(primary_index=0))
bb=("B",B,["A"],{})
I=(2,3)


def fixture(delta=0.):
    c,d,g,cov,_=rf()
    d[V].attrs["physical_definition"]="instantaneous PM2.5 concentration at true model centres"
    for name,physical in dict(wind="wind_speed",temperature="air_temperature").items():
        cov[name].attrs["physical_variable"]=physical
    primary=d.copy(deep=True)
    primary[V].values[I]=np.nan
    backup=d.copy(deep=True).assign_attrs(source_id="distinct modeled native donor source")
    backup[V].values[I]+=delta
    return replace(c,sources=(EcoDataBundle(primary),EcoDataBundle(backup))),primary,backup


def test_real_independent_model_gap_contributes_to_new_B_values_and_clock():
    c,d,donor=fixture()
    change,dd,_=fixture(3.12)
    xr.testing.assert_identical(d,dd)
    a=run(c,graph(aa)).data.dataset
    assert a[V].values[I]==donor[V].values[I]
    keep=d[V].notnull()
    np.testing.assert_array_equal(a[V].where(keep),d[V])
    pipeline=run(c,graph(aa,bb));out=pipeline.data.dataset
    assert backend_report(pipeline,B)["actual_upstream_model_feature_used"] is True
    newer=run(change,graph(aa,bb)).data.dataset
    assert abs(newer[V]-out[V]).max().item()>.01
    assert out[V].attrs["source_role"]=="model_estimate"
    with xr.open_dataset(BytesIO(artifact(out,"new-joint-modeled-fallback.nc",V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],out[V]);assert nc.time.values==T


@pytest.mark.parametrize("fault",["measured","held","reuse","clock","definition","reused-weather","detached"])
def test_no_relabeling_or_stale_fallback_feature(fault):
    c,d,donor=fixture()
    if fault=="held":donor=donor.assign_attrs(split="holdout")
    if fault=="measured":donor=donor.assign_attrs(source_role="measured")
    if fault=="reuse":donor=donor.assign_attrs(source_id=d.attrs["source_id"])
    if fault=="clock":donor=donor.assign_coords(time=T+np.timedelta64(1,"h"))
    if fault=="definition":donor[V].attrs["physical_definition"]="some different value support"
    q=replace(c,sources=(c.sources[0],EcoDataBundle(donor)))
    if fault=="detached":
        away=run(c,graph(aa)).data.dataset
        # A detached field does not inject its values as a verified joint
        # predictor, even if the field contains plausible native metadata.
        q=replace(c,sources=(EcoDataBundle(away),))
        with pytest.raises(ValueError,match="Declare independent covariate names"):
            run(q,graph((bb[0],B,["source:0"],{})))
    elif fault=="reused-weather":
        # Claiming already used primary/donor as independent weather is
        # rejected even if geometry, units and all array sizes match.
        f=c.auxiliaries[0].assign_attrs(source_id=donor.attrs["source_id"])
        with pytest.raises(ValueError,match="independent native modeled sources"):
            run(replace(q,auxiliaries=(f,)),graph(aa,bb))
    else:
        with pytest.raises(ValueError,match="independent native modeled sources|same actual scalar time|same actual scalar coordinates"):
            run(q,graph(aa,bb))
