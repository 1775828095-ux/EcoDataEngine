"""A verified complete live median never pads times or reruns an exact full clock."""
from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds, run, graph, ctx, VAR, physical_grid, netcdf


def test_live_verified_median_exact_same_axis_typed_skip_but_existing_subset_is_real():
    raw=genuine_spatial_bounds(physical_grid("2025-04-03T03",7,instantaneous=True))
    raw.time.attrs.update(time_basis="UTC",timezone="UTC")
    c=ctx(raw)
    data=raw.time.values
    a=("A","spatial.median_filter",["source:0"],{})
    b=("B","temporal.raster_nearest",["A"],{})
    def requested(times):
        return replace(c,parameters={"raster_target_times":list(map(str,times))})
    before=run(c,graph(a)).data.dataset
    with pytest.raises(DAGError) as info:
        run(requested(data),graph(a,b))
    details=info.value.details
    assert details["kind"]=="no_new_information"
    guard=details["no_operation"]
    assert guard["executed"] is False and guard["reason_code"]=="NATIVE_MEDIAN_ALREADY_AT_ALL_REQUESTED_UTC_TIMES"
    smaller=data[[1,2,5]]
    selected=run(requested(smaller),graph(a,b)).data.dataset
    np.testing.assert_array_equal(selected[VAR],before[VAR].values[[1,2,5]])
    np.testing.assert_array_equal(selected.raster_nearest_original_utc_donor,smaller)
    for times in ([str(data[0])+"+02:00",str(data[1])],
                  [str(data[0]),str(data[-1]+np.timedelta64(1,"m"))]):
        with pytest.raises(ValueError):
            run(requested(times),graph(a,b))
    netcdf(selected,VAR)
