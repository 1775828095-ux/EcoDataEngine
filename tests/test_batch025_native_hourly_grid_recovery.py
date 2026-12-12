"""Recover true native cell-hour gaps before actual horizontal computations."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_workflow_spatial_gap49 import FINE,COARSE,TIME,add_bounds,ctx


def native():
    y,x=np.meshgrid(FINE,FINE,indexing="ij")
    reference=275.+x+2*y
    clock=pd.date_range(pd.Timestamp(TIME)-pd.Timedelta(hours=2),periods=7,freq="h")
    data=np.arange(7.)[:,None,None]+reference
    data[2]=np.nan
    attrs=dict(data_kind="continuous",units="K",physical_variable="air_temperature",
        temporal_semantics="instantaneous",spatial_semantics="cell_mean",time_basis="UTC")
    raw=xr.Dataset({"x":(("time","lat","lon"),data,attrs),
                    "uncertainty":(("time","lat","lon"),np.full(data.shape,.23),
                        dict(uncertainty_kind="standard_deviation",uncertainty_for_variable="x",units="K"))},
        coords={"time":clock,"lat":list(FINE),"lon":list(FINE)},
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="true-source-hourly-area",source_role="simulation"))
    return add_bounds(raw,FINE,np.linspace(0,2,5))


@pytest.mark.parametrize("method,operator,target",[
    ("linear","spatial.regrid.bilinear",(.34,.73,1.17,1.57)),
    ("ffill","spatial.conservative",COARSE),
    ("nearest","spatial.median_filter",FINE),
])
def test_exact_hour_baseline_works_only_on_verified_native_cube_and_feeds_actual_B(method,operator,target):
    raw=native()
    c=ctx(raw,target=target)
    c=replace(c,model_constraints=dict(unit="K"))
    a=operation("A","baseline.temporal_"+method,["source:0"])
    selected=operation("hour","bridge.select_time",["A"],timestamps=[str(TIME)])
    b=operation("B",operator,["hour" if method=="nearest" else "A"])
    steps=(a,selected,b) if method=="nearest" else (a,b)
    output_A=run(c,a)
    np.testing.assert_array_equal(output_A.x.values[[0,1,3,4,5,6]],raw.x.values[[0,1,3,4,5,6]])
    assert output_A.x.attrs["spatial_semantics"]=="cell_mean" and output_A.x.attrs["source_role"]=="model_estimate"
    assert output_A.x__recovered.sum().item()==16 and output_A.uncertainty.isnull().sum().item()==16
    actual=run(c,*steps)
    if method=="nearest":
        np.testing.assert_allclose(actual.x,median_filter(raw.x.values[1],size=3,mode="reflect"))
        assert actual.x.attrs["spatial_semantics"]=="grid_estimate"
        assert actual.x.attrs["native_temporal_recovery_provenance"]=="x__recovered"
        assert "recovery_mask" not in actual.x.attrs and "uncertainty" not in actual
    else:
        assert actual.x.shape==(7,len(target),len(target))
        assert actual.x.attrs["spatial_semantics"]==("grid_estimate" if method=="linear" else "cell_mean")
        with xr.open_dataset(BytesIO(artifact(actual,"actual.nc","x")[0][1])) as reopened:
            mask=reopened[reopened.x.attrs["native_temporal_recovery_provenance"]]
            assert mask.dims==("time","recovery_source_lat","recovery_source_lon")
            assert mask.sum().item()==16 and "recovery_mask" not in reopened.x.attrs
    update=raw.copy(deep=True);update.x.values[1]+=4.
    alternative=run(replace(c,sources=(EcoDataBundle(update),)),*steps)-actual
    if method=="nearest":np.testing.assert_allclose(alternative.x,4.)
    else:np.testing.assert_allclose(alternative.x.isel(time=2),4. if method=="ffill" else 2.)
    wrong=raw.copy(deep=True);wrong.time.attrs["timezone"]="CST"
    with pytest.raises(DAGError,match="regular unique actual UTC"):
        run(replace(c,sources=(EcoDataBundle(wrong),)),a)
    with pytest.raises(DAGError,match="promoted station"):
        bad=raw.copy(deep=True);bad.x.attrs["spatial_semantics"]="point_estimate"
        run(replace(c,sources=(EcoDataBundle(bad),)),a)
    edge=raw.copy(deep=True);edge.x.values[0,0,0]=np.nan
    left=platform_registry().get(a["algorithm"]).run(replace(c,sources=(EcoDataBundle(edge),))).data.dataset
    assert np.isnan(left.x.values[0,0,0])


def test_native_scope_refuses_unknown_bounds_locked_labels_and_oversized_lazy_source():
    from dask import delayed
    import dask.array as da

    raw=native()
    check=platform_registry().get("baseline.temporal_linear")
    def eligible(ds):
        return check.compatibility(ctx(ds,target=FINE))
    absent=raw.drop_vars("lat_bounds")
    assert not eligible(absent).eligible
    assert "Locked scoring" in str(eligible(raw.assign_attrs(split="acceptance")).reasons)
    interval=raw.copy(deep=True)
    interval.x.attrs["temporal_semantics"]="interval_mean"
    assert "intervals are not hourly point labels" in str(eligible(interval).reasons)
    @delayed
    def should_never_load():
        raise AssertionError("Oversized grid materialized during cap check")
    coords={"time":raw.time.values[:3],"lat":np.linspace(.01,2.,1000),"lon":np.linspace(.01,2.,1000)}
    huge=xr.Dataset({"x":(("time","lat","lon"),da.from_delayed(should_never_load(),
        shape=(3,1000,1000),dtype=float),dict(raw.x.attrs))},coords=coords,attrs=dict(raw.attrs))
    why=eligible(huge)
    assert not why.eligible and "limited to bounded" in str(why.reasons)
