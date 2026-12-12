"""Pressure sample minima and fallback keep exact physical roles and clocks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import LEVELS, P, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import COARSE, FINE, ctx


def test_point_pressure_minimum_is_a_sample_statistic_not_an_areal_or_interpolated_minimum():
    raw=raw_profile()
    raw.x.attrs["spatial_semantics"]="point_sample"
    c=ctx(raw,target=COARSE)
    a=operation("A","spatial.xarray_min",["source:0"])
    b=pnode("B",("A",))
    minimum=run(c,a)
    assert minimum.x.attrs["spatial_statistic"]=="sample_min"
    assert minimum.x.attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(minimum.pressure,LEVELS)
    np.testing.assert_allclose(minimum.x,raw.x.values.reshape(3,2,2,2,2).min(axis=(2,4)))
    after=run(c,a,b)
    assert after.x.attrs["spatial_statistic"]=="interpolated_sample_min"
    netcdf(after,scalar=False)
    revised=raw.copy(deep=True);revised.x.values[1]+=1.
    moved=run(replace(c,sources=(EcoDataBundle(revised),)),a,b)
    np.testing.assert_allclose(moved.x-after.x,.75)
    exact=run(c,a,pnode("B",("A",),(900.,)))
    assert exact.x.attrs["spatial_statistic"]=="sample_min"


def test_pressure_profile_fallback_matches_true_pressure_clock_provenance_and_gap_only():
    primary=raw_profile()
    secondary=raw_profile().assign_attrs(source_id="independent-pressure-fallback")
    secondary.x.values[:]+=2.
    primary.x.values[1,1,1]=np.nan
    initial=ctx(primary,target=FINE)
    c=lambda other:replace(initial,sources=(EcoDataBundle(primary),EcoDataBundle(other)))
    a=operation("A","fusion.series_missing_fallback",["source:0","source:1"],primary_index=0)
    b=pnode("B",("A",))
    filled=run(c(secondary),a)
    retained=primary.x.values.copy();retained[1,1,1]=secondary.x.values[1,1,1]
    np.testing.assert_array_equal(filled.x,retained)
    out=run(c(secondary),a,b)
    netcdf(out,scalar=False)
    varied=secondary.copy(deep=True);varied.x.values[1,1,1]+=4.
    changed=run(c(varied),a,b)
    delta=changed.x.values-out.x.values
    assert np.abs(delta[0,1,1]-3.)<1e-8 and np.count_nonzero(delta)>0 and (abs(delta)>1e-8).sum()==1
    pressure=secondary.copy(deep=True);pressure.pressure.attrs["units"]="Pa"
    with pytest.raises(DAGError,match="same labelled real pressure levels"):
        run(c(pressure),a,b)
    with pytest.raises(DAGError,match="Locked scoring fields"):
        run(c(secondary.assign_attrs(split="acceptance")),a,b)
    with pytest.raises(DAGError,match="distinct verified source identities"):
        run(c(secondary.assign_attrs(source_id=primary.attrs["source_id"])),a,b)
    bad_clock=secondary.assign_coords(time=pd.Timestamp(secondary.time.values)+pd.Timedelta(hours=1))
    with pytest.raises(DAGError,match="same actual scalar time"):
        run(c(bad_clock),a,b)
