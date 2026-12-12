from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.raster_temporal import RasterTimeInterpolation, _VERIFIED_MONTHLY_STATION_RASTER_NEAREST
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import model,V


def test_exact_monthly_station_scope_keeps_daily_mask_and_does_not_move_intervals():
    native,c=model()
    # This test isolates the exact-window kernel; live monthly-ratio and
    # independent earlier paired resources are separately exercised end to end.
    raw=native.copy(deep=True)
    homes=np.isfinite(raw[V].values)
    raw[V].values[~homes]=2.6
    raw[V].attrs["recovery_mask"]=V+"__recovered"
    raw[V+"__recovered"]=(raw[V].dims,(~homes).astype("uint8"))
    times=raw.time.values
    p=RasterTimeInterpolation("nearest")
    proof={"_verified_station_raster_nearest":_VERIFIED_MONTHLY_STATION_RASTER_NEAREST}
    c=replace(c,sources=(EcoDataBundle(raw),),parameters=dict(c.parameters,**proof))
    subset=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,times[[0,7]]))))
    output=p.run(subset).data.dataset
    np.testing.assert_array_equal(output[V+"__recovered"],raw[V+"__recovered"].values[[0,7]])
    np.testing.assert_array_equal(output.time_bounds,raw.time_bounds.values[[0,7]])
    exact=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,times))))
    assert p.no_operation(exact)["executed"] is False
    bad=replace(c,parameters=dict(c.parameters,raster_target_times=[str(times[7]+np.timedelta64(1,"h"))]))
    assert not p.compatibility(bad).eligible
