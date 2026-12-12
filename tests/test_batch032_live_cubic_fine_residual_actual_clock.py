"""A recovered fine anchor may affect B only on common physical UTC support."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def test_cubic_intermediate_recovered_value_reaches_true_new_time_and_mismatch_fails():
    x=hour(5).drop_vars("time_bounds")
    x.time.attrs.update(time_basis="UTC")
    x.time.attrs.pop("bounds",None)
    x[VAR].attrs.update(temporal_semantics="instantaneous",physical_definition="actual instantaneous temperature",
                        spatial_semantics="grid_estimate")
    fine=x.isel(time=[0,2,4]).copy(deep=True).assign_attrs(source_id="independent-actual-fine-model")
    fine[VAR].values[1,2,2]=np.nan
    y=np.linspace(float(x.lat.min())-.01,float(x.lat.max())+.01,4)
    l=np.linspace(float(x.lon.min())-.01,float(x.lon.max())+.01,4)
    coarse=x.interp(lat=y,lon=l,kwargs={"fill_value":"extrapolate"}).assign_attrs(source_id="independent-actual-coarse-model")
    c=replace(ctx(fine),sources=(EcoDataBundle(fine),EcoDataBundle(coarse)),
        target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),parameters={"raster_target_times":list(map(str,x.time.values))})
    a=dict(id="A",algorithm="reconstruction.grid_gap_cubic",parents=["source:0"],parameters={"grid_gap_recovery":True})
    b=dict(id="B",algorithm="fusion.visible_anchor_residual",parents=["A","source:1"],
           parameters={"fine_index":0,"residual_strength":1.})
    p=pipe()
    def run(c):
        return p.run_graph(c,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset
    result=run(c)
    more=fine.copy(deep=True)
    for i,j in ((2,1),(1,2),(2,3),(3,2)):more[VAR].values[1,i,j]+=1.5
    delta=run(replace(c,sources=(EcoDataBundle(more),c.sources[1])))[VAR]-result[VAR]
    assert delta.values[2,2,2]>1.0 and delta.values[1,2,2]==pytest.approx(delta.values[2,2,2]/2)
    np.testing.assert_array_equal(result.time,x.time)
    bad=coarse.copy(deep=True);bad[VAR].values-=273.15;bad[VAR].attrs["units"]="degC"
    with pytest.raises(DAGError,match="native unit"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(bad))))
    with pytest.raises(DAGError,match="bracketed"):
        run(replace(c,parameters={"raster_target_times":[str(x.time.values[0]-np.timedelta64(1,"h"))]}))
