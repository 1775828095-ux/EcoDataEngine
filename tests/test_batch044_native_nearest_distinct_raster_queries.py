"""After actual native-grid nearest recovery, a separate grid clock uses traceable original donors."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch037_physical_two_utc_axes import native,runner,ctx,VAR


def test_true_native_nearest_to_new_raster_nearest_preserves_both_time_proofs():
    d=native(6);t=d.time.values
    d[VAR].values[2,2,2]=np.nan
    q=t[2]+np.timedelta64(16,"m")
    c=replace(ctx(d),parameters=dict(raster_target_times=[str(q)]))
    a=dict(id="A",algorithm="baseline.temporal_nearest",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.raster_nearest",parents=["A"],parameters={})
    actual=runner(c,a);y=runner(c,a,b)
    np.testing.assert_array_equal(y[VAR].values[0],actual[VAR].values[2])
    moved=d.copy(deep=True);moved[VAR].values[1,2,2]+=1.55
    shift=runner(replace(c,sources=(EcoDataBundle(moved),)),a,b)
    np.testing.assert_allclose((shift[VAR]-y[VAR]).values[0,2,2],1.55,atol=1.e-9)
    assert y[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    assert y.native_nearest_recovered_anchor_contribution[0,2,2].item()
    assert y.native_nearest_input_recovered_cells.sum().item()==1
    f,_=artifact(y,"native-baseline-nearest-original-donor.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as re:
        np.testing.assert_array_equal(re.native_recovery_anchor_time,t)
        np.testing.assert_array_equal(re.raster_nearest_original_utc_donor,[t[2]])
        np.testing.assert_array_equal(re.lat_bounds,d.lat_bounds)
    for invalid in ([str(t[-1]+np.timedelta64(1,"h"))],[str(t[0]-np.timedelta64(1,"h"))],[str(q),str(q)],[str(q)+"Z"]):
        with pytest.raises(DAGError,match="bracketed"):
            runner(replace(c,parameters={"raster_target_times":invalid}),a,b)
    with pytest.raises(DAGError) as identical:
        runner(replace(c,parameters={"raster_target_times":list(map(str,t))}),a,b)
    assert identical.value.details["no_operation"]["reason_code"]=="NATIVE_NEAREST_GRID_ALREADY_AT_REQUESTED_UTC_TIMES"
    assert identical.value.trace[-1]["executed"] is False
