"""KNN real bounded hourly estimates may supply complete days, not synthetic observations."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import pipe

V="precip"
H=np.timedelta64(1,"h")
CUT=np.datetime64("2025-06-02T00:00","ns")


def dataset(start,depth,source,role):
    dates=start+np.arange(len(depth))*H
    d=xr.Dataset({V:("time",depth,dict(units="mm",physical_variable="precipitation_amount",
        physical_definition="Original one-hour bounded UTC precipitation depth",temporal_semantics="accumulation",
        spatial_semantics="point",source_role=role,data_kind="continuous")),
        "time_bounds":(("time","bounds"),np.column_stack((dates,dates+H)))},
       coords=dict(time=dates,lat=35.5,lon=112.2),attrs=dict(crs="EPSG:4326",station_id="same-verified-site",
        time_basis="UTC",source_id=source,source_role=role,**({"split":"train"} if role=="measured" else {})))
    d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2024-01-01"
    return d


def edge_feats(n,method,parent,**opts):
    return dict(id=n,algorithm=method,parents=[parent],parameters=opts)


def test_bounded_hourly_knn_to_honest_utc_day_preserves_actual_estimates_and_noop():
    depth=.2+.11*(2+np.cos(np.arange(144)*.28))
    depth[28]=np.nan
    active=dataset(CUT,depth,"original-rainfall-app-model","model_estimate")
    observed=dataset(CUT-96*24*H,.3+.18*(1+np.sin(.26*np.arange(720))),
                     "independent-earlier-rainfall-measured-archive","measured")
    p=replace(AlgorithmContext((EcoDataBundle(active),),V,"continuous"),parameters=dict(
       verified_station_target=station_target_from_dataset(observed,V),allow_training=True,
       prior_resources={"training_reference":observed}))
    a=edge_feats("hour","baseline.temporal_calendar_knn","source:0")
    s=edge_feats("day","temporal.semantic_resample","hour",target_time_frequency="1D")
    x=edge_feats("site","bridge.station_series","day",series_kind="daily_precipitation")
    b=edge_feats("daily","reconstruction.daily_linear","site")
    def invoke(context,*nodes):
        return pipe().run_graph(context,dict(nodes=list(nodes),output=nodes[-1]["id"]),allow_method_replanning=False).data.dataset
    hourly=invoke(p,a);mask=V+"__recovered"
    assert hourly[V].attrs["temporal_semantics"]=="interval_total" and hourly[mask].sum().item()==1
    native=replace(p,model_constraints={"output_unit":"mm/day"})
    day=invoke(native,a,s,x)
    np.testing.assert_allclose(day[V].values.ravel(),hourly[V].values.reshape(-1,24).sum(axis=1))
    np.testing.assert_array_equal(day[mask].values.ravel(),[0,1,0,0,0,0])
    delta=observed.copy(deep=True);delta[V].values+=.15
    moved=replace(native,parameters=dict(native.parameters,prior_resources={"training_reference":delta}))
    np.testing.assert_allclose((invoke(moved,a,s,x)[V]-day[V]).values.ravel(),[0,.15,0,0,0,0])
    exported,_,_=export_dataset_as(day,"bounded-model-24h","NetCDF",V)
    with xr.open_dataset(BytesIO(exported)) as ready:
        np.testing.assert_array_equal(ready.time_bounds,day.time_bounds)
        np.testing.assert_array_equal(ready[mask],day[mask])
    with pytest.raises(DAGError,match="没有缺口|no gaps"):
        invoke(p,a,s,x,b)
    with pytest.raises(DAGError,match="Unsupported temporal semantics"):
        invoke(p,a,dict(s,parameters={"target_time_frequency":"2D"}))
