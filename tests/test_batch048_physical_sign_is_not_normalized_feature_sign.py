from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import pipe

def test_physical_nonnegative_raw_channel_does_not_impose_sign_on_standardized_feature():
    z=np.datetime64("2025-03-12T17:00:00","ns")
    yy=np.linspace(30,30.5,6);xx=np.linspace(110,110.5,6);y,x=np.indices((6,6))
    v="pm25";physical="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
    expected=4.+.3*x+.2*y;expected[2,3]=-.7
    coords=dict(time=[z],lat=yy,lon=xx)
    src=xr.Dataset({v:(("time","lat","lon"),expected[None],dict(units="ug m-3",physical_variable=physical,
         temporal_semantics="instantaneous",data_kind="continuous",spatial_semantics="grid_estimate",time_basis="UTC"))},
         coords=coords,attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="actual modeled PM archive",source_role="simulation",workflow_field_name=v))
    src.time.attrs.update(timezone="UTC")
    aux=xr.Dataset({"humidity":(("lat","lon"),56.+.34*y+.52*x,dict(units="%",physical_variable="relative_humidity",
        data_kind="continuous",spatial_semantics="grid_estimate"))},coords=dict(lat=yy,lon=xx,time=z),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent meteorological actual archive"))
    c=AlgorithmContext((EcoDataBundle(src),),"feature_stack","continuous",tuple(yy),tuple(xx),auxiliaries=(aux,),
        model_constraints={"nonnegative":True,"unit":"ug m-3","output_unit":"1"})
    a=dict(id="A",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    sel=dict(id="S",algorithm="bridge.select_time",parents=["A"],parameters={"timestamps":[str(z)]})
    p=dict(id="P",algorithm="raster_task.spatial.nearest",parents=["S"],parameters={})
    b=dict(id="B",algorithm="scale.semantic_stack",parents=["P"],parameters={})
    def run(c,*nodes):return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    result=run(c,a,sel,p,b);out=result.data.dataset
    assert result.report["quality"]["feature_stack_raw_physical_sign_check"]["variable"]==v
    assert out.feature_stack.min().item()<0. and out[v].values[2,3]==0. and out.time.values==z
    np.testing.assert_array_equal(out[v],np.maximum(expected,0.))
    change=src.copy(deep=True); change[v].values[0,2,3]=1.4
    more=run(replace(c,sources=(EcoDataBundle(change),)),a,sel,p,b).data.dataset
    assert more[v].values[2,3]==1.4 and float(abs(more.feature_stack-out.feature_stack).max())>.07
    missing=src.isel(time=0,drop=False)
    with pytest.raises(ValidationError,match="原值通道出现物理上不允许的负值"):
        run(replace(c,sources=(EcoDataBundle(missing),)),dict(b,parents=["source:0"]))
    with xr.open_dataset(BytesIO(artifact(out,"validated-raw-and-standardized-feature.nc","feature_stack")[0][1])) as reread:
        np.testing.assert_array_equal(reread[v],out[v])
        np.testing.assert_array_equal(reread.feature_stack,out.feature_stack)
