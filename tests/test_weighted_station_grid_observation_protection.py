"""Evidence of native or supplied uncertainty is not permission to change measured rows."""
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle, TransformRecord

V="rain"
A="fusion.station_grid_monthly_ratio"
B="fusion.uncertainty_weighted"


def field(source, values, *, mixed=False):
    times=np.datetime64("2024-05-14","ns")+np.arange(6)*np.timedelta64(1,"D")
    ds=xr.Dataset({
        V:("time",np.asarray(values,dtype=float),dict(
            units="mm/day",physical_variable="precipitation_amount",temporal_semantics="accumulation",
            spatial_semantics="point",time_basis="UTC")),
        "uncertainty":("time",.19+.014*np.arange(6),dict(units="mm/day",uncertainty_kind="standard_deviation")),
        "time_bounds":(("time","bounds"),np.column_stack([times, times+np.timedelta64(1,"D")])),
        },coords=dict(time=times,lat=34.3,lon=110.6),
        attrs=dict(source_id=source,station_id="observed fixed station",time_basis="UTC",crs="EPSG:4326"))
    ds.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    if mixed:
        ds.attrs["fusion_method"]="station_grid_prior_monthly_ratio"
        ds["rain__recovered"]=("time",np.array([0,0,1,0,0,0],dtype=np.uint8))
        ds[V].attrs["recovery_mask"]="rain__recovered"
    return ds


def execute(left, right, *, historical=False, sidecar=False):
    history=(TransformRecord(A,{"filled":1},6,6),) if historical else ()
    params={}
    if sidecar:
        cal=left[[V,"time_bounds"]].rename({V:"uncertainty"}).copy(deep=True)
        cal.uncertainty.values=.25+.004*np.arange(6)
        cal.uncertainty.attrs["uncertainty_kind"]="standard_deviation"
        cal.attrs.update(ecodata_resource_role="output_uncertainty",ecodata_resource_for=left.attrs["source_id"],
            ecodata_resource_variable=V,uncertainty_for_algorithm=A,ecodata_resource_provenance="independent_calibration",
            calibration_end="2023-05-25")
        params["workflow_uncertainty_candidates"]=(cal,)
    ctx=AlgorithmContext((EcoDataBundle(left,history),EcoDataBundle(right)),V,"continuous",parameters=params)
    return execute_field_graph(dict(nodes=[dict(id="b",algorithm=B,parents=["source:0","source:1"],parameters={})],
                                    output="b"),platform_registry(),ctx)


@pytest.mark.parametrize(("metadata","history","sidecar"), [(True,False,False),(False,True,False),(True,True,True)])
def test_mixed_station_product_preserves_observations_not_background_average(metadata,history,sidecar):
    d=field("mixed gauge product",[1.,2.,3.,4.,5.,6.],mixed=metadata)
    p=field("independent collocated amount",[2.,3.,4.,5.,6.,7.])
    with pytest.raises(ValueError,match="protect retained observations"):
        execute(d,p,historical=history,sidecar=sidecar)
    np.testing.assert_array_equal(d[V].values,[1,2,3,4,5,6])


def test_unrelated_native_daily_model_channels_remain_connectable():
    a=field("independent model 1",[1.,2.,3.,4.,5.,6.])
    b=field("independent model 2",[2.,3.,4.,5.,6.,7.])
    result,_=execute(a,b)
    np.testing.assert_allclose(result[V],.5*(a[V]+b[V]))
