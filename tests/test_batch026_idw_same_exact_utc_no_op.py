"""IDW time evidence comes from actual instantaneous conditioning measurements."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation,run
from test_workflow_spatial_gap49 import FINE,TIME,ctx,grid,time_stamp


def test_actual_verified_idw_clock_is_retained_and_exact_selection_is_not_new():
    raw=time_stamp(grid(FINE,shift=4))
    q=pd.DataFrame(dict(latitude=[.35,.46,1.52,1.43],longitude=[.37,1.43,.46,1.38],
        value=[6.3,8.1,7.5,9.7],unit="1",split="train",qc_flag="VALID",time=pd.Timestamp(TIME)))
    q.attrs.update(source_role="measured",source_id="independent-same-UTC-observations",
        time_basis="UTC",temporal_semantics="instantaneous")
    c=ctx(raw,observations=q,parameters={"observation_crs":"EPSG:4326"})
    a=operation("A","fusion.idw",["source:0"])
    b=operation("B","bridge.select_time",["A"],timestamps=[str(TIME)])
    result=run(c,a)
    assert result.time.dims==() and result.time.values==TIME
    assert result.x.attrs["source_role"]=="model_estimate"
    file,_=artifact(result,"idw.nc","x")
    with xr.open_dataset(BytesIO(file[1])) as product:
        xr.testing.assert_allclose(product.x,result.x)
        assert product.time.values==TIME
    shifted=run(replace(c,observations=q.assign(value=q.value+2.)),a)
    np.testing.assert_allclose(shifted.x-result.x,2.)
    with pytest.raises(DAGError) as no_op:
        run(c,a,b)
    assert no_op.value.details["no_operation"]["reason_code"]=="EXACT_SINGLE_UTC_IDW_SNAPSHOT"
    assert no_op.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    with pytest.raises(DAGError,match="labelled time"):
        run(c,a,dict(b,parameters=dict(timestamps=[str(TIME+np.timedelta64(1,'h'))])))
    with pytest.raises(DAGError,match="labelled time"):
        run(replace(c,sources=(EcoDataBundle(result),)),dict(b,parents=["source:0"]))
    with pytest.raises(DAGError,match="labelled time"):
        run(replace(c,observations=q.drop(columns="time")),a,b)
    copied=q.copy();copied.attrs["source_id"]="copied-geometry-as-measurements"
    geometry=raw.assign_attrs(source_id=copied.attrs["source_id"])
    wrong=replace(c,sources=(EcoDataBundle(geometry),),observations=copied)
    with pytest.raises(DAGError,match="labelled time"):
        run(wrong,a,b)
