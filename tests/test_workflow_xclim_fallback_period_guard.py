"""Certified xclim monthly means can support a missing month, not a different statistic."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.algorithms.xclim_monthly_support import stamp_monthly_support
from ecodata.core.schemas import EcoDataBundle, TransformRecord

A="temporal.xclim_statistics"
B="fusion.series_missing_fallback"
V="temperature"
T=pd.date_range("2024-07-01",periods=3,freq="MS")
E=T+pd.offsets.MonthBegin(1)

def _fixture():
    dictionary=dict(units="K",physical_variable="air_temperature",spatial_semantics="point",
                    temporal_semantics="interval_mean",time_basis="UTC",statistic="mean")
    a=xr.Dataset({V:("time",[284.,285.,287.],dictionary),
        "time_bounds":(("time","bounds"),np.column_stack([T.values,E.values]))},
        coords=dict(time=T,lat=30.2,lon=110.1),attrs=dict(time_basis="UTC",crs="EPSG:4326",source_id="complete-daily-sensor"))
    a.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    b=a.copy(deep=True).assign_attrs(source_id="independent-monthly-sensor")
    # Scheduled complete monthly report has no observation due to missing daily coverage.
    b[V].values[:]=[283.5,np.nan,287.2]
    a=stamp_monthly_support(a,V,a,"MS",T,E,(E-T).days)
    a[V].attrs["xclim_target_frequency"]="MS"
    history=(TransformRecord(A,dict(statistic="mean",target_frequency="MS"),92,3),)
    return EcoDataBundle(a,history),b


def _run(a,b,*,primary=1):
    ctx=AlgorithmContext((a,EcoDataBundle(b)),V,"continuous")
    return execute_field_graph(dict(nodes=[dict(id="f",algorithm=B,parents=["source:0","source:1"],
        parameters={"primary_index":primary})],output="f"),platform_registry(),ctx)


def test_complete_xclim_month_can_fill_independent_matching_missing_month():
    a,b=_fixture()
    out,report=_run(a,b)
    np.testing.assert_array_equal(out[V].values,[283.5,285.,287.2])
    assert report[-1]["outputs"]["field"]["metadata"]["report"]["filled"]==1
    with pytest.raises(ValueError,match="没有可补缺口") as skipped:
        _run(a,b,primary=0)
    assert skipped.value.details["kind"]=="no_new_information"


@pytest.mark.parametrize(("fault","target"), [("max","same explicitly declared statistical reducer"),
         ("unknown","same explicitly declared statistical reducer"),("clock","verified UTC clock"),("bounds","same declared time interval")])
def test_equal_month_label_does_not_admit_different_reducer_clock_or_bounds(fault,target):
    a,b=_fixture()
    if fault=="max":
        b[V].attrs["statistic"]="max"
    if fault=="unknown":
        b[V].attrs.pop("statistic")
    if fault=="clock":
        b.attrs["timezone"]="local"
    if fault=="bounds":
        b["time_bounds"]=(b.time_bounds.dims,b.time_bounds.values+np.timedelta64(2,"h"))
    with pytest.raises(ValueError,match=target):
        _run(a,b)
