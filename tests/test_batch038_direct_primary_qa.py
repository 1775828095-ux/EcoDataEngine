"""Actual coefficient blend is not an error estimate or shared QA evidence."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import pipe

PRIMARY="fusion.primary_weighted_mean"
Q="fusion.quality_aware"
V="pm"
T=np.datetime64("2025-04-29T13:26","ns")


def fixture():
    y=np.linspace(27,27.27,6);x=np.linspace(112.4,112.7,6)
    iy,ix=np.indices((6,6))
    truth=12+.71*iy+.54*ix+.13*ix*iy+.21*np.sin(.34*ix)
    random=np.random.default_rng(38038)
    items=[]
    for i in range(3):
        m=truth*(1.02+.03*i)+.24*np.cos((.4+.16*i)*ix)+random.normal(0,.21+.03*i,truth.shape)
        ds=xr.Dataset({V:(("lat","lon"),m)},coords=dict(lat=y,lon=x,time=T),attrs=dict(
            source_id=f"distinct-native-pollution-{i}",source_role="model_estimate",crs="EPSG:4326",time_basis="UTC"))
        ds[V].attrs.update(units="ug m-3",physical_variable="fine_particulate_concentration",data_kind="continuous",
            spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
        items.append(EcoDataBundle(ds))
    rr,ss=np.unravel_index([1,4,6,8,11,13,17,19,21,25,28,33],(6,6))
    obs=pd.DataFrame(dict(time=pd.Timestamp(T),latitude=y[rr],longitude=x[ss],
        split=["train"]*7+["validation"]*5,unit="ug m-3",
        variable="fine_particulate_concentration",station_id=[f"independent-station-{k}" for k in range(12)],
        qc_flag="VALID",value=truth[rr,ss]+random.normal(0,.18,12)))
    obs.attrs.update(crs="EPSG:4326",source_id="independent measured source",source_role="measured",
                     time_basis="UTC",quality_validation_scope="development_only")
    c=AlgorithmContext(tuple(items),V,"continuous",tuple(y),tuple(x),observations=obs,
                       parameters={"require_verified_quality_observations":True})
    a=dict(id="blend",algorithm=PRIMARY,parents=["source:0","source:1"],parameters=dict(primary_index=0,primary_share=.66))
    b=dict(id="QA",algorithm=Q,parents=["blend","source:2"],parameters={})
    return c,[a,b]


def execute(c,nodes):
    return pipe().run_graph(c,dict(nodes=nodes,output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def test_native_primary_share_is_not_a_measured_sigma_but_b_reads_it():
    c,g=fixture()
    p=execute(c,g[:1])
    np.testing.assert_allclose(p[V],.66*c.sources[0].dataset[V]+.34*c.sources[1].dataset[V],rtol=0,atol=1e-12)
    assert "uncertainty" not in p and "uncertainty_covariance_assumption" not in p.attrs
    end=execute(c,g)
    a=c.sources[1].dataset.copy(deep=True);a[V].values[-1,-1]+=.81
    out=execute(replace(c,sources=(c.sources[0],EcoDataBundle(a),c.sources[2])),g)
    assert float(abs(out[V]-end[V]).max())>.08
    raw=c.observations.copy(deep=True);raw.loc[0,"value"]+=.62
    out=execute(replace(c,observations=raw),g)
    assert float(abs(out[V]-end[V]).max())>.01
    bytes_,_,_=export_dataset_as(end,"actual-declared-beta-quality","NetCDF",V)
    with xr.open_dataset(BytesIO(bytes_)) as decoded:
        np.testing.assert_array_equal(decoded[V],end[V])
        assert decoded.time.values==T


@pytest.mark.parametrize("violation",["same_secondary_model","same_secondary_measurement","one_hour_late","protected_fit"])
def test_no_mistaken_independent_primary_peer(violation):
    c,g=fixture()
    if violation=="same_secondary_model":
        c=replace(c,sources=(*c.sources[:2],c.sources[1]))
        err="reuse a real declared primary-weighted contributor"
    elif violation=="same_secondary_measurement":
        c.observations.attrs["source_id"]=c.sources[1].dataset.attrs["source_id"]
        err="reuse a real declared primary-weighted contributor"
    elif violation=="one_hour_late":
        c.observations.time+=pd.Timedelta(hours=1)
        err="timestamp conflicts"
    else:
        c.observations.loc[0,"split"]="holdout"
        err="development-only"
    with pytest.raises(DAGError,match=err):
        execute(c,g)
