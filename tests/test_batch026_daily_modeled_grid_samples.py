"""Daily recovery may use one genuine same-site modeled result, not relabel it as measured."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation
from test_workflow_station_series import LOCATION,VAR,algorithm_context,dataset


@pytest.mark.parametrize("method",["nearest","linear","ffill"])
def test_actual_selected_modeled_point_reaches_daily_kernel_with_original_interval(method):
    raw=dataset("D",9,daily=True,missing=(4,))
    raw.attrs.update(source_role="model_estimate",source_id="original-point-grid-forecast")
    c=algorithm_context(raw)
    loc=c.parameters["verified_station_target"]
    site=xr.Dataset({VAR:("point",[5.],{"units":"mm/day","spatial_semantics":"point"})},
        coords=dict(lat=("point",[LOCATION[0]]),lon=("point",[LOCATION[1]])),
        attrs=dict(crs="EPSG:4326",entity_id=loc["entity_id"],source_role="measured",source_id=loc["source_id"]))
    c=replace(c,sources=(EcoDataBundle(raw),EcoDataBundle(site)))
    a=operation("A","bridge.grid_to_points",["source:0","source:1"],method="nearest")
    b=operation("B","reconstruction.daily_"+method,["A"])
    graph=dict(nodes=[a,b],output="B")
    registry=platform_registry()
    p=UnifiedAlgorithmPipeline(registry)
    result=p.run_graph(c,graph,auto_bridge=True,allow_method_replanning=False)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[a["algorithm"],"bridge.station_series",b["algorithm"]]
    out=result.data.dataset
    assert out[VAR].attrs["spatial_semantics"]=="point_estimate" and out.attrs["source_role"]=="model_estimate"
    reference=raw[VAR].sel(lat=LOCATION[0],lon=LOCATION[1],method="nearest").values.copy()
    expected=(reference[3]+reference[5])/2. if method=="linear" else reference[3]
    np.testing.assert_allclose(out[VAR].values[4,0,0],expected)
    retained=np.flatnonzero(np.isfinite(reference))
    np.testing.assert_array_equal(out[VAR].values[retained,0,0],reference[retained])
    changed=raw.copy(deep=True)
    y=int(np.argmin(abs(raw.lat.values-LOCATION[0])))
    x=int(np.argmin(abs(raw.lon.values-LOCATION[1])))
    changed[VAR].values[3,y,x]+=4.
    out2=p.run_graph(replace(c,sources=(EcoDataBundle(changed),EcoDataBundle(site))),graph,auto_bridge=True,
                     allow_method_replanning=False).data.dataset
    np.testing.assert_allclose((out2[VAR]-out[VAR]).values[4,0,0],2. if method=="linear" else 4.)
    attachment,_=artifact(out,"daily-located-output.nc",VAR)
    with xr.open_dataset(BytesIO(attachment[1])) as read:
        xr.testing.assert_allclose(read[VAR],out[VAR])
        np.testing.assert_array_equal(read.time_bounds,raw.time_bounds)
    sample=registry.get(a["algorithm"]).run(replace(c,parameters=dict(c.parameters,method="nearest"))).data
    bridge=registry.get("bridge.station_series")
    lc=replace(c,sources=(sample,),parameters=dict(c.parameters,series_kind="daily_precipitation"))
    wrong=replace(lc,parameters=dict(lc.parameters,verified_station_target=dict(loc,lat=LOCATION[0]+.1)))
    assert not bridge.compatibility(wrong).eligible
    assert not bridge.compatibility(replace(lc,sources=(EcoDataBundle(sample.dataset),))).eligible
    invalid=sample.dataset.copy(deep=True)
    invalid.time_bounds.values[4,1]-=np.timedelta64(1,"h")
    assert not bridge.compatibility(replace(lc,sources=(replace(sample,dataset=invalid),))).eligible
