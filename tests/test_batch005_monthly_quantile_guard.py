"""Batch 5 #14 and #29: actual monthly QDM/DQM and rejection of daily training."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

A="temporal.xclim_statistics"
VAR="temperature"
MODEL="verified-temperature-model-geometry"
P=dict(temporal_semantics="interval_mean",statistic="mean",target_frequency="MS",ape_complete_periods=True)

def day(begin,end,role):
    dates=pd.date_range(begin,end)
    days=np.arange(len(dates))
    x=281.+6.*np.sin(2*np.pi*days/365.25)+.3*np.cos(days/12)+days*.001
    if role=="training_reference":
        x=283.+8.2*np.sin(2*np.pi*days/365.25+.025)+.32*np.cos(days/13)+days*.0011
    elif role=="application":
        x=x+.7+.3*np.sin(.022*days)
    fields={VAR:(("time","lat","lon"),x[:,None,None]+np.arange(4).reshape(1,2,2)*.2,
                dict(units="K",physical_variable="air_temperature",physical_definition="UTC daily mean air temperature",
                     temporal_semantics="interval_mean",spatial_semantics="cell_mean",data_kind="continuous",time_basis="UTC")),
            "time_bounds":(("time","bounds"),np.column_stack([dates.values,(dates+pd.Timedelta(days=1)).values]))}
    ds=xr.Dataset(fields,coords=dict(time=dates,lat=[38.4,38.6],lon=[116.,116.2]),
                  attrs=dict(crs="EPSG:4326",time_basis="UTC",
                             source_id="earlier-independent-thermal-reference" if role=="training_reference" else MODEL))
    if role!="application":ds.attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=MODEL)
    if role=="training_reference":ds.attrs["ecodata_resource_provenance"]="measured"
    ds.time.attrs["bounds"]="time_bounds"
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return ds

def ctx(ds,**p):return AlgorithmContext((EcoDataBundle(ds),),VAR,"continuous",parameters=p,model_constraints={"unit":"K"})

def graph(b=None):
    a=dict(id="monthly",algorithm=A,parents=["source:0"],parameters=dict(P))
    return dict(nodes=[a,dict(id="bias",algorithm=b,parents=["monthly"],parameters=dict(nquantiles=10,adjustment_kind="+"))] if b else [a],
                output="bias" if b else "monthly")

@pytest.fixture(scope="module")
def ready():
    reg=platform_registry()
    if any(reg.get(x).spec.status!="available" for x in (A,"bias.xsdba_dqm","bias.xsdba_qdm")):
        pytest.skip("Actual xclim and xsdba required")
    pipe=UnifiedAlgorithmPipeline(reg)
    raw=(day("2022-01-01","2023-12-31","application"),
         day("2018-01-01","2020-12-31","historical_simulation"),
         day("2018-01-01","2020-12-31","training_reference"))
    app,hist,ref=(pipe.run_graph(ctx(d),graph(),auto_bridge=False).data.dataset for d in raw)
    assert app.sizes["time"]==24 and hist.sizes["time"]==ref.sizes["time"]==36
    assert hist.time_bounds.equals(ref.time_bounds)
    assert hist.xclim_daily_count.sel(time="2020-02-01").item()==29
    assert hist.time_bounds.values[-1,1]<app.time_bounds.values[0,0]
    return reg,pipe,raw,app,hist,ref

@pytest.mark.parametrize("method",["bias.xsdba_qdm","bias.xsdba_dqm"])
def test_actual_xclim_to_quantile_adjustment_uses_verified_independent_monthly_early_fields(ready,method):
    _,pipe,raw,app,hist,ref=ready
    params=dict(historical_simulation=hist[VAR].assign_attrs(split="train"),
                training_reference=ref[VAR].assign_attrs(split="train"),calibration_source_id=MODEL)
    result=pipe.run_graph(ctx(raw[0],**params),graph(method),auto_bridge=False)
    ds=result.data.dataset
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert ds[VAR].shape==(24,2,2) and np.isfinite(ds[VAR]).all()
    assert not np.allclose(ds[VAR],app[VAR])
    replay=result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert replay["training_samples"]==36 and replay["application_samples"]==24 and replay["training_application_overlap"]==0
    file,_=artifact(ds,"quantiles-on-complete-months.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        xr.testing.assert_allclose(reopened[VAR],ds[VAR])
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("method",["bias.xsdba_qdm","bias.xsdba_dqm"])
def test_reject_direct_daily_history_from_true_monthly_xclim_parent(ready,method):
    _,pipe,raw,app,_,_=ready
    params=dict(historical_simulation=raw[1][VAR].assign_attrs(split="train"),
                training_reference=raw[2][VAR].assign_attrs(split="train"),calibration_source_id=MODEL)
    single=dict(nodes=[dict(id="b",algorithm=method,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],output="b")
    with pytest.raises(Exception,match="not native daily values"):
        pipe.run_graph(ctx(app,**params),single,auto_bridge=False)
