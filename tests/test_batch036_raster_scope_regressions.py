from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch034_native_pm_projection_and_linear_gaps import fixture as pm_fixture
from test_batch034_temporal_bounded_raster_footprint import grid
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


def run(c,g):
    return pipe().run_graph(c,g,auto_bridge=False,allow_method_replanning=False)


def test_true_native_pm_projection_then_spatial_nearest_consumes_original_donor():
    from pyproj import Transformer
    d,c,a,b=pm_fixture()
    b=dict(b,algorithm="reconstruction.grid_gap_nearest",parameters={"grid_gap_recovery":True})
    g=dict(nodes=[a,b],output="B")
    x,y=np.meshgrid(d.lon.values,d.lat.values)
    projected=Transformer.from_crs("EPSG:4326", "EPSG:32649",always_xy=True).transform(x,y)
    distance=(projected[0]-projected[0][2,2])**2+(projected[1]-projected[1][2,2])**2
    distance[2,2]=np.inf
    donor=np.unravel_index(distance.argmin(),distance.shape)
    d[VAR].values[0,1,2]=3.4
    d[VAR].values[0,*donor]=-.3
    first=run(c,g).data.dataset
    assert first[VAR].values[0,2,2]==0 and first.grid_gap_recovered.values[0,2,2]
    move=d.copy(deep=True);move[VAR].values[0,*donor]=1.7
    second=run(replace(c,sources=(EcoDataBundle(move),)),g).data.dataset
    np.testing.assert_allclose((second[VAR]-first[VAR]).values[0,2,2],1.7)
    with pytest.raises(DAGError,match="explicitly nonnegative"):
        run(replace(c,model_constraints={"unit":"ug m-3"}),g)


def test_linear_cannot_redo_actual_already_selected_bounded_raster_clock():
    d=grid(1)
    c=ctx(d);t=d.time.values[0]
    a=dict(id="A",algorithm="raster_task.spatial.nearest",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.raster_linear",parents=["A"],parameters={})
    g=dict(nodes=[a,b],output="B")
    c=replace(c,parameters={"raster_target_times":[str(t)]})
    with pytest.raises(DAGError) as exact:
        run(c,g)
    receipt=exact.value.details["no_operation"]
    assert not receipt["executed"] and receipt["preserved_original_interval"]
    wrong=replace(c,parameters={"raster_target_times":[str(t+np.timedelta64(1,"h"))]})
    with pytest.raises(DAGError,match="Timed rectilinear raster"):
        run(wrong,g)
