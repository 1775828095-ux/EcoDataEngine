"""Full categorical fractions are not a scalar station calibration target."""
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


def test_actual_measured_land_class_composition_cannot_become_a_scalar_dynamic_field():
    y=32.1+np.arange(8)*.1
    x=111.1+np.arange(8)*.1
    yy,xx=np.indices((8,8))
    raw=xr.Dataset({"cover":(("lat","lon"),((xx+2*yy)%5!=0).astype("int16")+2,
                    dict(units="1",data_kind="categorical",spatial_semantics="cell_category",
                         physical_variable="land_cover"))},
          coords=dict(lat=y,lon=x),attrs={"crs":"EPSG:4326","source_id":"actual-native-land-cover"})
    c=AlgorithmContext((EcoDataBundle(raw),),"cover","categorical",
        tuple(y.reshape(4,2).mean(axis=1)),tuple(x.reshape(4,2).mean(axis=1)),model_constraints={"unit":"1"})
    p=UnifiedAlgorithmPipeline(platform_registry())
    a=dict(id="A",algorithm="spatial.xarray_fractions",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="bias.dynamic_regime",parents=["A"],parameters={})
    A=p.run_graph(c,dict(nodes=[a],output="A"),auto_bridge=False,allow_method_replanning=False).data.dataset
    assert A.cover.dims==("category","lat","lon")
    np.testing.assert_allclose(A.cover.sum("category"),1.,atol=1e-10)
    with pytest.raises(DAGError,match="compositional category fractions") as failure:
        p.run_graph(c,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False)
    assert failure.value.details["kind"]=="input_contract"
