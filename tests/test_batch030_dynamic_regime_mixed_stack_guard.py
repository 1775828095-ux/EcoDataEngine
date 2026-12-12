"""Complete measured observations do not authorize scalar fitting of a feature tensor."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from test_batch030_stack_physical_temperature_units import fixture,graph,A


def test_real_executed_stack_with_independent_dense_measurements_is_explicitly_rejected():
    c=fixture()
    y,x=np.meshgrid(np.linspace(.2,.8,5),np.linspace(.2,.8,6),indexing="ij")
    data=pd.DataFrame(dict(station_id=[f"measured-{i}" for i in range(x.size)],
        latitude=y.ravel(),longitude=x.ravel(),value=6.5+4*y.ravel()+2*x.ravel()+1.51,
        unit='degC',variable='air_temperature',split='train',qc_flag='VALID'))
    data.attrs.update(source_id="actual_independent_small_measured_survey",crs="EPSG:4326",source_role="measured")
    c=replace(c,variable="feature_stack",semantic_type="multidimensional_array",model_constraints={},observations=data)
    out=graph(c,A)
    assert out.feature_stack.shape==(4,4,4) and np.isfinite(out.feature_stack.values).all()
    b=dict(id="physical_calibration",algorithm="bias.dynamic_regime",parents=["stack"],parameters={})
    with pytest.raises(DAGError,match="mixed feature stack") as error:
        graph(c,A,b)
    assert error.value.details["kind"]=="input_contract"
