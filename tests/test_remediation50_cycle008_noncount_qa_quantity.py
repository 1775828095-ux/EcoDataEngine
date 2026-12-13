"""Strict QA cannot weight a known incompatible model-quantity declaration."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch024_prior_exact_spatial import backend_report
from test_batch029_qa_native_nearest_snapshot import fixture
from test_remediation50_cycle001_spatial import actual,op

A=("A","fusion.quality_aware",["source:0","source:1"],{})
B=op("B","spatial.nearest","A")


def prepared():
    c=fixture()
    one,two=[b.dataset.copy(deep=True) for b in c.sources]
    assert c.parameters["require_verified_quality_observations"] is True
    assert one.pm25.attrs["physical_variable"]==two.pm25.attrs["physical_variable"]=="pm25"
    one.attrs["source_role"]=two.attrs["source_role"]="simulation"
    y,x=np.indices(one.pm25.shape)
    val=one.pm25.values.copy()
    one.pm25.values[:]=val+2.7*np.sin(.57*y+.22*x)
    two.pm25.values[:]=.92*val+3.8+2.2*np.sin(.63*y+.29*x+.28)
    q=tuple(tuple(one[a].values[[1,3,5]]+.2*np.diff(one[a].values)[0]) for a in ("lat","lon"))
    return replace(c,target_lat=q[0],target_lon=q[1]),one,two


def compute(c,x,y):
    return actual(replace(c,sources=(EcoDataBundle(x),EcoDataBundle(y))),A,B)


@pytest.mark.parametrize("name",["air_temperature","mass_concentration_of_pm10_ambient_aerosol_particles_in_air"])
def test_known_different_explicit_families_refused_before_quality_fit_even_when_key_unit_match(name):
    c,one,two=prepared()
    two.pm25.attrs["physical_variable"]=name
    with pytest.raises(ValueError,match="Known QA model physical quantities conflict"):
        compute(c,one,two)


@pytest.mark.parametrize("name",["pm2.5","PM2P5 mass concentration",
    "mass_concentration_of_pm2p5_ambient_aerosol_particles_in_air",
    "mass_concentration_of_pm2p5_ambient_aerosol_in_air","surface_mass_concentration_pm25",
    "",None,"campaign_specific_derived_descriptor"])
def test_known_pm25_aliases_and_absent_or_unrecognized_descriptor_leave_existing_values(name):
    c,one,two=prepared()
    expected=compute(c,one,two)
    alternate=two.copy(deep=True)
    if name is None:
        del alternate.pm25.attrs["physical_variable"]
    else:
        alternate.pm25.attrs["physical_variable"]=name
    out=compute(c,one,alternate)
    np.testing.assert_array_equal(out.data.dataset.pm25,expected.data.dataset.pm25)
    q=backend_report(out,A[1])
    assert q["test_used_for_fitting_or_weighting"] is False
    assert 0.3<q["sources"][1]["weight"]<.5


def test_valid_same_pm_models_still_both_affect_real_nearest_and_output_readback():
    c,one,two=prepared(); r=compute(c,one,two);z=r.data.dataset
    alt=two.copy(deep=True);alt.pm25.values[1:6,1:6]+=2.8
    delta=float(abs(compute(c,one,alt).data.dataset.pm25-z.pm25).max())
    assert delta>.2
    bad=c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=13))
    with pytest.raises(ValueError,match="timestamp"):
        compute(replace(c,observations=bad),one,two)
    data,_,_=export_dataset_as(z,"genuine-two-pm-models-neearest","NetCDF","pm25")
    with xr.open_dataset(BytesIO(data)) as reopened:
        xr.testing.assert_equal(reopened.pm25,z.pm25)
    print(json.dumps(dict(VALID_STRICT_PM_MODELS=True, changed_matching_model_delta_B=delta,
                          EXPORT_NC=True, HELD_DATA_USED=False)))
