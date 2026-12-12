"""An uncertainty column declares its own scale; offsets apply only to values."""
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

REG=platform_registry()


def dataset(values, unit, sigma, sigma_units, source):
    return xr.Dataset({"t":(("lat","lon"), np.array(values), {"units":unit,"physical_variable":"air_temperature"}),
                       "uncertainty":(("lat","lon"), np.full((2,2),sigma),
                                  {"units":sigma_units,"uncertainty_kind":"standard_deviation"})},
                      coords={"lat":[40.,41.],"lon":[112.,113.]},
                      attrs={"crs":"EPSG:4326","source_id":source})


def run(data, weighted=True):
    step={"id":"a","algorithm":"units.harmonize","parents":["source:0"],"parameters":{"target_unit":"degC"}}
    fused={"id":"b","algorithm":"fusion.uncertainty_weighted","parents":["a","source:1"],"parameters":{}}
    graph={"nodes":[step,fused] if weighted else [step],"output":"b" if weighted else "a"}
    return execute_field_graph(graph,REG,AlgorithmContext(tuple(EcoDataBundle(s) for s in data),"t","continuous"))


@pytest.mark.parametrize("sigma,sigma_units", [(.5,"degC"),(.9,"degF"),(.9,"delta_degF"),(.5,"K")])
def test_actual_conversion_uses_own_sigma_scale_when_weighting(sigma,sigma_units):
    base=np.array([[22.,23.],[20.,25.]])
    a=dataset(1.8*base+32,"degF",sigma,sigma_units,"fahrenheit-sensor")
    b=dataset(base+.9,"degC",.8,"degC","independent-celsius-sensor")
    values,trace=run((a,b))
    receipt=next(step for step in trace if step["operation"]=="units.harmonize")["outputs"]["field"]["metadata"]["report"]
    assert receipt["uncertainty_from_unit"]==sigma_units and receipt["uncertainty_offset_applied"] is False
    np.testing.assert_allclose(values.t,(base/.5**2+(base+.9)/.8**2)/(1/.5**2+1/.8**2))
    np.testing.assert_allclose(values.uncertainty,np.sqrt(1/(1/.5**2+1/.8**2)))
    actual,_=run((a,),weighted=False)
    np.testing.assert_allclose(actual.uncertainty,.5)
    assert actual.uncertainty.attrs["units"]=="degC"


@pytest.mark.parametrize("sigma_label", [None, "", "mm", "unknown"])
def test_harmonizer_rejects_unsupported_or_missing_sigma_unit(sigma_label):
    raw=dataset([[70.,71.],[72.,73.]],"degF",.5,sigma_label,"thermometer")
    with pytest.raises(ValueError, match="Uncertainty requires its own declared compatible unit"):
        run((raw,),weighted=False)


def test_noop_value_unit_does_not_skip_declared_sigma_unit():
    raw=dataset([[20.,21.],[22.,23.]],"degC",.9,"degF","thermometer")
    out,_=run((raw,),weighted=False)
    np.testing.assert_array_equal(out.t,raw.t)
    np.testing.assert_allclose(out.uncertainty,.5)
    assert out.uncertainty.attrs["units"]=="degC"
