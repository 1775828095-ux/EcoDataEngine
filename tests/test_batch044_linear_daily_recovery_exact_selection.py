"""Exact date selection retains a live daily linear point's true recovery flags."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import LI,V,model,node,run


def test_live_linear_recovery_binary_mask_with_exact_native_days():
    d,c=model()
    requested=d.time.values[[2,7,13]]
    c=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,requested))))
    a=node("a",LI,"source:0")
    b=node("b","temporal.raster_nearest","a")
    out=run(c,a,b)
    recovered=V+"__recovered"
    np.testing.assert_array_equal(out[recovered].values.ravel(),[0,1,0])
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds.sel(time=requested))
    moved=d.copy(deep=True);moved[V].values[6]+=.8
    nxt=run(replace(c,sources=(EcoDataBundle(moved),)),a,b)
    np.testing.assert_allclose((nxt[V]-out[V]).values.ravel(),[0,.4,0])
    with xr.open_dataset(BytesIO(out.to_netcdf())) as back:
        np.testing.assert_array_equal(back[recovered],out[recovered])
        np.testing.assert_array_equal(back.time_bounds,out.time_bounds)
    late=dict(c.parameters,raster_target_times=[str(requested[1]+np.timedelta64(6,"h"))])
    with pytest.raises(DAGError,match="cannot move an interval"):
        run(replace(c,parameters=late),a,b)


def test_forged_nonbinary_mask_on_actual_live_parent_is_refused():
    d,c=model()
    registry=platform_registry()
    got=registry.get(LI).run(c).data
    assert got.history[-1].method==LI
    bad=got.dataset.copy(deep=True)
    bad[V+"__recovered"].values[7]=2
    fake=replace(got,dataset=bad)
    c=replace(c,sources=(fake,),parameters=dict(c.parameters,raster_target_times=[str(d.time.values[7])]))
    nearest=registry.get("temporal.raster_nearest")
    check=nearest.compatibility(c)
    assert not check.eligible and any("actual binary recovery-day mask" in why for why in check.reasons)
    with pytest.raises(SchemaError,match="actual binary recovery-day mask"):
        nearest.run(c)
