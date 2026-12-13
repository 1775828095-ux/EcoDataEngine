"""Legitimate signed categorical codes are not negative physical quantities."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch042_category_fractions_raster_nonnegative_noop import ctx,V,run


def test_live_category_mode_refuses_nonnegative_before_mutating_signed_codes():
    c=ctx()
    g=c.sources[0].dataset.copy(deep=True)
    g[V].values[g[V].values==1]=-2
    g[V].values[g[V].values==4]=0
    g[V].attrs["flag_values"]=np.array([-2,0,8])
    c=replace(c,sources=(EcoDataBundle(g),))
    a=dict(id="actual_category_mode",algorithm="spatial.xarray_most_common",parents=["source:0"],parameters={})
    b=dict(id="cannot_project_nominal_codes",algorithm="constraint.series_nonnegative",parents=[a["id"]],parameters={})
    observed=run(replace(c,model_constraints={"unit":"1"}),a).data.dataset
    # Zero itself is a real class here. A later check for nonexistent codes
    # would not detect -2 being incorrectly folded into that other class.
    assert set(np.unique(observed[V]))=={-2,0,8}
    with pytest.raises(ValueError,match="Nominal category codes are not physical values"):
        run(c,a,b)


def test_explicitly_nonnegative_continuous_model_series_keeps_its_physical_zero():
    times=np.datetime64("2025-03-01T00:00", "ns")+np.arange(3)*np.timedelta64(1,"h")
    v="fvc"; grid=xr.Dataset({v:(("time",),[-.16,0.,.41],
           dict(units="1",data_kind="continuous",physical_variable="fractional_vegetation_cover",
                spatial_semantics="point_estimate",temporal_semantics="instantaneous"))},
           coords=dict(time=times,lat=30.14,lon=110.34),
           attrs=dict(source_role="model_estimate",source_id="known modeled FVC series",crs="EPSG:4326",time_basis="UTC"))
    grid.time.attrs["timezone"]="UTC"
    c=replace(ctx(),sources=(EcoDataBundle(grid),),variable=v,semantic_type="continuous",target_lat=None,target_lon=None,
              parameters={})
    b=dict(id="range",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    actual=run(c,b).data.dataset
    np.testing.assert_array_equal(actual[v],[0.,0.,.41])
    with pytest.raises(ValueError,match="explicitly nonnegative"):
        run(replace(c,model_constraints={"unit":"1"}),b)
