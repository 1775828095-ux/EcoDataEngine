from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour,ctx,pipe,VAR


@pytest.mark.parametrize(("algorithm","code"),[
    ("raster_task.fusion.idw","RASTER_IDW"),
    ("raster_task.spatial.bilinear","RASTER_BILINEAR"),
    ("raster_task.station.pykrige_ordinary","RASTER_ORDINARY_KRIGE"),
    ("raster_task.station.metpy_linear","RASTER_METPY"),
])
def test_actual_raster_kernel_existing_aligned_utc_does_not_select_again(algorithm,code):
    raw=hour().isel(time=3)
    c=ctx(raw)
    engine=pipe()
    a=dict(id="a",algorithm=algorithm,parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="bridge.select_time",parents=["a"],parameters={"timestamps":[str(raw.time.values)]})
    out=engine.run_graph(c,dict(nodes=[a],output="a"),auto_bridge=False,allow_method_replanning=False).data.dataset
    assert np.isfinite(out[VAR]).all() and out[VAR].dims==("lat","lon") and out.time.dims==()
    xr.testing.assert_equal(out.time_bounds,raw.time_bounds)
    changed=raw.copy(deep=True);changed[VAR].values[:]+=.8
    shifted=engine.run_graph(replace(c,sources=(EcoDataBundle(changed),)),dict(nodes=[a],output="a"),
                             auto_bridge=False,allow_method_replanning=False).data.dataset
    np.testing.assert_allclose(shifted[VAR]-out[VAR],.8,rtol=0,atol=1e-8)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as d:
        xr.testing.assert_allclose(d[VAR],out[VAR]);xr.testing.assert_equal(d.time_bounds,out.time_bounds)
    graph=dict(nodes=[a,b],output="b")
    with pytest.raises(DAGError) as event:
        engine.run_graph(c,graph,auto_bridge=False,allow_method_replanning=False)
    assert event.value.details["kind"]=="no_new_information"
    proof=event.value.details["no_operation"]
    assert proof["reason_code"]==f"EXACT_SINGLE_UTC_{code}_SNAPSHOT"
    assert proof["preserved_time_bounds"] and proof["executed"] is False
    assert event.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    wrong=dict(nodes=[a,dict(b,parameters={"timestamps":[str(raw.time.values+np.timedelta64(1,'h'))]})],output="b")
    with pytest.raises(DAGError,match="labelled time"):
        engine.run_graph(c,wrong,auto_bridge=False,allow_method_replanning=False)
    with pytest.raises(DAGError,match="labelled time"):
        engine.run_graph(c,dict(nodes=[dict(b,parents=["source:0"])],output="b"),auto_bridge=False)
    naked=raw.drop_vars("time_bounds")
    naked.time.attrs.pop("bounds")
    with pytest.raises(DAGError,match="labelled time"):
        engine.run_graph(replace(c,sources=(EcoDataBundle(naked),)),graph,auto_bridge=False)
