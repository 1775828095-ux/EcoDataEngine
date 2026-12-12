"""Only the named, original physical member is passed downstream for unit conversion."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_cross_scale_stack import _dataset

V='temperature'
A=dict(id="stack",algorithm="scale.semantic_stack",parents=["source:0","source:1","source:2"],parameters={})
B=dict(id="unit",algorithm="units.harmonize",parents=["stack"],parameters={"target_unit":"K"})


def fixture(delta=0.):
    fine=np.linspace(.0625,.9375,8);mid=np.linspace(.125,.875,4);coarse=np.linspace(0,1,2)
    x,y=np.meshgrid(coarse,coarse)
    raw_t=6.5+4*y+2*x+.75*x*y
    raw_t[0,0]+=delta
    raw=_dataset(V,raw_t,coarse,coarse,units="degC").dataset
    raw[V].attrs.update(physical_variable="air_temperature",standard_name="air_temperature",spatial_semantics="grid_estimate")
    lai=_dataset("LAI",1+mid[:,None]+mid[None,:],mid,mid,units="m2 m-2").dataset
    land=_dataset("landuse",np.tile([1,1,2,2,1,1,2,2],(8,1)),fine,fine,kind="categorical").dataset
    return AlgorithmContext(tuple(EcoDataBundle(d) for d in (raw,lai,land)),V,"continuous",
                            tuple(mid),tuple(mid),model_constraints={"unit":"degC","output_unit":"K"})


def graph(c,*ns):
    r=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(ns),output=ns[-1]['id']),auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return r.data.dataset


def test_actual_stack_only_requested_raw_temperature_is_converted():
    c=fixture()
    unconverted=graph(replace(c,variable="feature_stack",semantic_type="multidimensional_array",model_constraints={}),A)
    assert unconverted.feature_stack.shape==(4,4,4)
    np.testing.assert_allclose(unconverted.landuse__fraction_1+unconverted.landuse__fraction_2,1.,atol=1e-6)
    b=graph(c,A,B)
    assert set(b.data_vars)=={V} and b[V].attrs["units"]=="K" and "normalization" not in b.attrs
    np.testing.assert_allclose(b[V],unconverted[V]+273.15,rtol=0,atol=1e-9)
    other=graph(fixture(1.6),A,B)
    expected=1.6*(1-np.array(c.target_lat))[:,None]*(1-np.array(c.target_lon))[None,:]
    np.testing.assert_allclose(other[V]-b[V],expected,rtol=0,atol=1e-9)
    data,_,_=export_dataset_as(b,"verified_physical_temperature_channel","NetCDF",V)
    with xr.open_dataset(BytesIO(data)) as readback:
        xr.testing.assert_equal(readback[V],b[V])


@pytest.mark.parametrize("issue,text",[
    ("normalization","dimensionless feature vector"),
    ("category","verified explicitly named continuous physical"),
    ("undefined","One unambiguous explicitly named"),
    ("duplicate","One unambiguous explicitly named"),
    ("scoring","Protected scoring data"),
])
def test_disallows_other_fields_and_protected_inputs(issue,text):
    c=fixture()
    if issue=="normalization":
        c=replace(c,variable="feature_stack",semantic_type="multidimensional_array",model_constraints={})
    if issue in {"category","undefined"}:
        c=replace(c,variable="landuse" if issue=="category" else "wind_speed")
    if issue=="duplicate":
        src=c.sources[0].dataset
        c=replace(c,sources=(c.sources[0],EcoDataBundle(c.sources[1].dataset.assign(temperature=src[V])),
                            c.sources[2]))
    if issue=="scoring":
        c=replace(c,sources=(*c.sources[:2],EcoDataBundle(c.sources[2].dataset.assign_attrs(split="final_test"))))
    with pytest.raises(DAGError,match=text):
        graph(c,A,B)
