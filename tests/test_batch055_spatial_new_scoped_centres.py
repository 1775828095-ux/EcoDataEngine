from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_native_station_rf_roles import test_native_live_forest_is_resampled_to_other_actual_centres as actual_rf_centres
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup


@pytest.mark.parametrize("case,group,op",[
    (1,"background","raster_task.spatial.xarray_cubic"),(11,"background","raster_task.pchip"),
    (81,"weather","raster_task.pchip"),(86,"weather","raster_task.spatial.nearest")])
def test_verified_live_native_forest_not_unknowingly_fitted_at_other_centres(case,group,op):
    actual_rf_centres(group,op)


@pytest.mark.parametrize("case,op",[(6,"raster_task.spatial.nearest"),(21,"spatial.xarray_cubic")])
def test_detail_actual_native_values_receive_true_new_centre_grid(case,op):
    c,d,t=detail_setup()
    q,dest=after_area(c,d,5,6)
    previous=run(c,graph(A)).data.dataset
    if case==6:
        s=("select","bridge.select_time",[A[0]],{"timestamps":[str(t[2])]})
        middle=(s,)
        field=previous[VAR].isel(time=2).sel(lat=dest.lat,lon=dest.lon,method="nearest")
    else:
        middle=()
        field=previous[VAR].regrid.cubic(dest)
    b=("new",op,[middle[-1][0] if middle else A[0]],{})
    res=run(q,graph(A,*middle,b))
    out=res.data.dataset
    np.testing.assert_allclose(out[VAR],field,rtol=0,atol=1e-9)
    assert backend_report(res,op)["verified_detail_native_centres_used"] is True
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    if case==6:
        np.testing.assert_array_equal(out.time,np.asarray(t[2]))
    else:
        np.testing.assert_array_equal(out.time,t)
    changed=run(change_one(q,d),graph(A,*middle,b)).data.dataset
    delta=float(abs(changed[VAR]-out[VAR]).max())
    assert delta>.4
    for bad,reason in ((dest.assign_attrs(split="holdout"),"distinct approved"),
                       (dest.assign_attrs(source_id=d.attrs["source_id"]),"separately identified")):
        with pytest.raises(ValueError,match=reason):
            run(replace(q,parameters={**q.parameters,"target_grid":bad}),graph(A,*middle,b))
    netcdf(out,VAR)
    log(case=case,A_only_K=delta,same_real_native_UTC=True,NC=True)
