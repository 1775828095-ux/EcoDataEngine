from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run
from test_batch049_measured_calendar_month_recovery import inputs, V, A

B = "raster_task.nonnegative"
a = ("A", A, ["source:0"], {})
b = ("B", B, ["A"], {})


def test_verified_earlier_calendar_repaired_daily_rain_needs_no_reclip():
    app, ref, c = inputs(0.)
    c = replace(c, model_constraints={"nonnegative":True, "unit":"mm/day"})
    before = run(c,graph(a)).data.dataset
    assert np.isfinite(before[V]).all() and before[V+"__recovered"].sum().item()==1
    with pytest.raises(ValueError) as err:
        run(c, graph(a,b))
    proof = err.value.details["no_operation"]
    assert proof["status"]=="SKIPPED_NO_NEW_INFORMATION"
    assert proof["reason_code"]=="VERIFIED_CALENDAR_RECOVERY_ALREADY_NONNEGATIVE"
    assert proof["retained_estimated_days"]==1 and proof["executed"] is False
    np.testing.assert_array_equal(before.time_bounds, app.time_bounds)
    # A legitimately negative original modeled daily value needs actual
    # correction. Do not apply the skip to a detached or raw source.
    bad=app.copy(deep=True);bad[V].values[3]=-.2
    # Independent physically defined bounded regional modeled rain, not
    # a measured station promoted to gridded support.
    good_grid=xr.Dataset({V:(("time","lat","lon"),np.full((len(bad.time),2,2),1.1),
            dict(bad[V].attrs,spatial_semantics="grid_estimate")),
        "time_bounds":bad.time_bounds},
        coords=dict(time=bad.time,lat=[bad.lat.item()-.05,bad.lat.item()+.05],
            lon=[bad.lon.item()-.05,bad.lon.item()+.05]),
        attrs=dict(crs="EPSG:4326",source_role="model_estimate",time_basis="UTC",
            source_id="controlled-natively-2x2-original-model-not-station"))
    good_grid[V].values[3,0,0]=-.2
    p=replace(c,sources=(EcoDataBundle(good_grid),))
    clipped=run(p,graph((b[0],B,["source:0"],{}))).data.dataset
    assert clipped[V].isel(time=3,lat=0,lon=0).item()==0.
    np.testing.assert_array_equal(clipped.time_bounds,good_grid.time_bounds)
