from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def grid(n):
    d=hour(n)
    for axis in ("lat","lon"):
        x=d[axis].values
        d[axis+"_bounds"]=((axis,"edges"),x[:,None]+(x[1]-x[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    return d


def test_strict_semantic_subset_preserves_time_and_native_area_geometry():
    d=grid(12)
    # Native spatial endpoints have their own label convention. Assignment
    # must not align these labels against the new temporal CF edge coordinates.
    for axis in ("lat","lon"):
        key=axis+"_bounds"
        d[key]=((axis,"bounds"),d[key].values.copy())
    d=d.assign_coords(bounds=["from","to"])
    chosen=d.time.values[[0,6]]
    c=replace(ctx(d),parameters={"raster_target_times":list(map(str,chosen))})
    a=dict(id="A",algorithm="temporal.semantic_resample",parents=["source:0"],parameters={"target_time_frequency":"3h"})
    b=dict(id="B",algorithm="temporal.raster_nearest",parents=["A"],parameters={})
    p=pipe();g=dict(nodes=[a,b],output="B")
    out=p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
    r=out.data.dataset
    np.testing.assert_allclose(r[VAR],d[VAR].values.reshape(4,3,6,6).mean(axis=1)[[0,2]])
    np.testing.assert_array_equal(r.time_bounds,np.column_stack((chosen,chosen+np.timedelta64(3,"h"))))
    blob,_,_=export_dataset_as(r,"strict-semantic-native-grid","NetCDF",VAR)
    with xr.open_dataset(BytesIO(blob)) as read:
        for axis in ("lat","lon"):
            key=axis+"_bounds"
            assert read[axis].attrs["bounds"]==key
            np.testing.assert_array_equal(read[key],d[key])
    wrong=replace(c,parameters={"raster_target_times":[str(chosen[1]+np.timedelta64(1,"h"))]})
    with pytest.raises(DAGError,match="cannot move an interval"):
        p.run_graph(wrong,g,auto_bridge=False,allow_method_replanning=False)
