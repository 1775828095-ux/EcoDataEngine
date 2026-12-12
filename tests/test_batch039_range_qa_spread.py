"""Only where the live QA output is changed does its old spread become unavailable."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch038_direct_primary_qa import fixture,execute,V,T

A=dict(id="quality",algorithm="fusion.quality_aware",parents=["source:0","source:1"],parameters={})
B=dict(id="range",algorithm="constraint.declared_range_projection",parents=["quality"],parameters={})


def case():
    c,_=fixture()
    p,q=[s.dataset.copy(deep=True) for s in c.sources[:2]]
    for ds in (p,q):
        ds[V].values[:]/=20.
        ds[V].attrs.update(units="1",physical_variable="fractional_vegetation_cover")
    p[V].values[-1,-1]=.995;q[V].values[-1,-1]=.991
    obs=c.observations.copy(deep=True)
    obs["value"]=(obs.value/19.2).clip(upper=.96);obs["unit"]="1";obs["variable"]="fractional_vegetation_cover"
    return replace(c,sources=(EcoDataBundle(p),EcoDataBundle(q)),observations=obs,
        parameters={**c.parameters,"target_valid_range":[0.,.89]})


def test_authorized_projection_masks_actual_QA_spread_only_where_recomputed():
    c=case()
    native=execute(c,[A])
    proj=execute(c,[A,B])
    outside=native[V].values>.89
    assert 0<outside.sum()<outside.size
    np.testing.assert_allclose(proj[V],np.clip(native[V],0.,.89),rtol=0,atol=0)
    spread=proj.fusion_uncertainty
    assert np.isnan(spread.values[outside]).all()
    np.testing.assert_array_equal(spread.values[~outside],native.fusion_uncertainty.values[~outside])
    assert "unknown for values changed" in spread.attrs["uncertainty_scope"]
    f,_=artifact(proj,"scoped-constrained-vegetation-range",V)
    with xr.open_dataset(BytesIO(f[1])) as out:
        assert out.time.values==T
        np.testing.assert_array_equal(out[V],proj[V])
        np.testing.assert_array_equal(out.fusion_uncertainty,spread)
    with pytest.raises(ValueError,match="Explicit finite physical range"):
        execute(replace(c,parameters={k:v for k,v in c.parameters.items() if k!="target_valid_range"}),[A,B])


def test_unchanged_projection_retains_spread_without_altering_its_meaning():
    c=case()
    wide=replace(c,parameters={**c.parameters,"target_valid_range":[0.,2.]})
    base=execute(wide,[A]);after=execute(wide,[A,B])
    xr.testing.assert_equal(base.fusion_uncertainty,after.fusion_uncertainty)
    assert "uncertainty_scope" not in after.fusion_uncertainty.attrs
