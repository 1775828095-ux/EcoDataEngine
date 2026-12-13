from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch034_temporal_bounded_raster_footprint import grid
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


def run(c,a,b,wanted):
    cc=replace(c,parameters={"raster_target_times":list(map(str,wanted))})
    return pipe().run_graph(cc,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset


def test_actual_exact_selection_to_fresh_linear_bracket():
    d=grid(7).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs["temporal_semantics"]="instantaneous"
    native=d.time.values
    c=ctx(d)
    a=dict(id="A",algorithm="bridge.select_time",parents=["source:0"],parameters={"timestamps":list(map(str,native[::2]))})
    b=dict(id="B",algorithm="temporal.raster_linear",parents=["A"],parameters={})
    target=native[1::2]
    result=run(c,a,b,target)
    expected=(d[VAR].values[::2][:-1]+d[VAR].values[::2][1:])/2
    np.testing.assert_allclose(result[VAR],expected)
    delta=d.copy(deep=True)
    delta[VAR].values[2,2,2]+=2.
    delta[VAR].values[1,2,2]+=500.
    new=run(replace(c,sources=(EcoDataBundle(delta),)),a,b,target)
    np.testing.assert_allclose((new[VAR]-result[VAR])[:,2,2],[1.,1.,0.])
    assert result.time.attrs["timezone"]=="UTC"
    raw,_,_=export_dataset_as(result,"genuine-distinct-UTC","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as restored:
        np.testing.assert_array_equal(restored.lat_bounds,d.lat_bounds)
        np.testing.assert_array_equal(restored[VAR],result[VAR])
    with pytest.raises(DAGError,match="bracketing"):
        run(c,a,b,[native[0]-np.timedelta64(1,"h")])
    with pytest.raises(DAGError,match="strict existing subset"):
        run(c,a,b,[native[2]])
    with pytest.raises(DAGError) as exact:
        run(c,a,b,native[::2])
    assert exact.value.details["kind"]=="no_new_information" and not exact.value.details["no_operation"]["executed"]
    bounded=grid(7)
    with pytest.raises(DAGError,match="true instantaneous"):
        run(ctx(bounded),a,b,target)
