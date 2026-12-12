"""A true closure proof is not just the sum; all categorical fractions must stay bounded."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch042_category_fractions_raster_nonnegative_noop import A,V,ctx,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid,pair
from test_raster_pchip_scoped_interval import VAR,ctx as scalar_context

SC="bias.xsdba_scaling"


def test_live_fractions_with_valid_earlier_independent_compositions_cannot_use_univariate_scaling():
    c=ctx()
    raw=c.sources[0].dataset.copy(deep=True)
    raw[V].values[:,:2,:2]=8.
    earlier=raw.assign_coords(time=raw.time.values-np.timedelta64(60,"D")).copy(deep=True)
    earlier.time.attrs.update(timezone="UTC")
    earlier[V].values[:,:2,:2]=1.
    measured=earlier.copy(deep=True).assign_attrs(source_id="distinct measured land cover resolution survey")
    measured[V].values[:,:2,:2]=8.
    a=dict(id="valid_area_fractions",algorithm=A,parents=["source:0"],parameters={})
    b=dict(id="independent_component_scaling",algorithm=SC,parents=[a["id"]],parameters={"adjustment_kind":"+"})
    h,o=[run(replace(c,sources=(EcoDataBundle(ds),)),a).data.dataset[V] for ds in (earlier,measured)]
    simulated=run(replace(c,sources=(EcoDataBundle(raw),)),a).data.dataset[V]
    for composition in (simulated,h,o):
        assert np.isfinite(composition.values).all()
        assert (composition>=0).all() and (composition<=1).all()
        np.testing.assert_allclose(composition.sum("category"),1.,rtol=0,atol=1e-9)
    expected_invalid=simulated+(o-h).mean("time")
    assert float(expected_invalid.min())<-.99 and float(expected_invalid.max())>1.99
    np.testing.assert_allclose(expected_invalid.sum("category"),1.,rtol=0,atol=1e-9)
    c=replace(c,sources=(EcoDataBundle(raw),),model_constraints={"unit":"1"},
        parameters={**c.parameters,"historical_simulation":h.assign_attrs(split="train"),
        "training_reference":o.assign_attrs(split="train"),"calibration_source_id":raw.attrs["source_id"]})
    with pytest.raises(ValueError,match="Univariate Scaling cannot calibrate a closed category composition"):
        run(c,a,b)


def test_dimensionless_scalar_fractional_vegetation_is_not_a_category_composition():
    now=physical_grid("2025-07-01",4)
    old=physical_grid("2023-07-01",20)
    measured=physical_grid("2023-07-01",20,reference=True)
    iy,ix=np.indices(now[VAR].shape[1:])
    for j,ds in enumerate((now,old,measured)):
        ds[VAR].attrs.update(units="1",physical_variable="fractional_vegetation_cover")
        ds[VAR].values[:]=.28+.012*iy+.021*ix+.003*np.arange(len(ds.time))[:,None,None]+(.05 if j==2 else 0)
    result=run(replace(scalar_context(now),parameters=pair(now,old,measured),model_constraints={"unit":"1"}),
         dict(id="valid_scalar_fvc_scaling",algorithm=SC,parents=["source:0"],parameters={"adjustment_kind":"+"})).data.dataset
    np.testing.assert_allclose(result[VAR],now[VAR]+.05,rtol=0,atol=1e-10)
