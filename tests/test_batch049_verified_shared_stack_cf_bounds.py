from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import VAR, hour, ctx, pipe

def fixture():
    main=hour(1).assign_attrs(workflow_field_name=VAR)
    dt=ctx(main)
    t=main.time.values[0]
    y,x=np.indices((len(dt.target_lat),len(dt.target_lon)))
    met=xr.Dataset({"humidity":(("lat","lon"),49.+.2*y+.17*x,dict(units="%",physical_variable="relative_humidity",
        temporal_semantics="interval_mean",spatial_semantics="grid_estimate",data_kind="continuous")),
        "time_bounds":(("edges",),main.time_bounds.values[0].copy())},
        coords=dict(time=t,lat=list(dt.target_lat),lon=list(dt.target_lon)),
        attrs=dict(crs="EPSG:4326",source_id="independent physical humidity support",time_basis="UTC"))
    met.time.attrs.update(timezone="UTC",bounds="time_bounds")
    c=replace(dt,variable="feature_stack",auxiliaries=(met,),model_constraints={"output_unit":"1"})
    return c,main,met

A=dict(id="A",algorithm="raster_task.pchip",parents=["source:0"],parameters={})
B=dict(id="B",algorithm="scale.semantic_stack",parents=["A"],parameters={})

def run(c):return pipe().run_graph(c,dict(nodes=[A,B],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset

def test_exact_common_real_cf_bounds_are_retained_without_changing_feature_values():
    c,main,met=fixture()
    a=main.time.values[0]
    actual=run(c)
    assert actual.time.ndim==0 and actual.time.attrs["bounds"]=="time_bounds" and actual.time.values==a
    np.testing.assert_array_equal(actual.time_bounds,met.time_bounds)
    assert actual.feature_stack.shape[0]==2 and float(actual.feature_stack.min())<0.
    np.testing.assert_array_equal(actual.humidity,met.humidity)
    with xr.open_dataset(BytesIO(artifact(actual,"interval-stacked-physical-fields.nc","feature_stack")[0][1])) as ds:
        np.testing.assert_array_equal(ds.time_bounds,met.time_bounds)
        np.testing.assert_array_equal(ds.feature_stack,actual.feature_stack)
        assert ds.time.attrs["bounds"]=="time_bounds"
    # Existing genuine instantaneous fields retain their numeric values and do
    # not acquire synthetic bounds when both independent channels are instants.
    before=main.drop_vars("time_bounds")
    before[VAR].attrs["temporal_semantics"]="instantaneous";before.time.attrs.pop("bounds")
    weather=met.drop_vars("time_bounds")
    weather.humidity.attrs["temporal_semantics"]="instantaneous";weather.time.attrs.pop("bounds")
    legacy=run(replace(c,sources=(EcoDataBundle(before),),auxiliaries=(weather,)))
    assert "time_bounds" not in legacy
    np.testing.assert_array_equal(legacy.feature_stack,actual.feature_stack)

@pytest.mark.parametrize("kind",["more_hours","instantaneous","lost_bounds","unverified_clock"])
def test_no_promoting_missing_wrong_or_instantaneous_support_into_actual_shared_window(kind):
    c,main,met=fixture()
    if kind=="more_hours":
        met.time_bounds.values[1]+=np.timedelta64(2,"h")
    if kind=="instantaneous":
        met=met.drop_vars("time_bounds")
        met.humidity.attrs["temporal_semantics"]="instantaneous";met.time.attrs.pop("bounds")
    if kind=="lost_bounds":met=met.drop_vars("time_bounds")
    if kind=="unverified_clock":
        met.time.attrs["timezone"]="Asia/Shanghai";met.attrs.pop("time_basis")
    with pytest.raises(DAGError,match="actual UTC intervals"):
        run(replace(c,auxiliaries=(met,)))
