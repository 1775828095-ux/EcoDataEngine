"""An inherited grid clock and sigma cannot replace the measured IDW recipe."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

A=dict(id="idw",algorithm="fusion.idw",parents=["source:0"],parameters={})
B=dict(id="w",algorithm="fusion.uncertainty_weighted",parents=["idw","source:1"],parameters={})


def execute(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def test_actual_idw_weighting_rejects_shifted_unverified_stations_and_never_reuses_grid_uncertainty():
    epoch=pd.Timestamp("2025-04-16T12:25:00")
    coords=dict(time=epoch.to_datetime64(),lat=[30.,30.1,30.2],lon=[110.,110.1,110.2])
    d=xr.Dataset({"temperature":(("lat","lon"),np.arange(9.).reshape(3,3)+280)},
        coords=coords,attrs=dict(time_basis="UTC",crs="EPSG:4326",source_id="only-the-grid"))
    d.temperature.attrs.update(units="K",physical_variable="temperature",
        spatial_semantics="grid_estimate",temporal_semantics="instantaneous",time_basis="UTC")
    d["uncertainty"]=xr.full_like(d.temperature,.7)
    d.uncertainty.attrs.update(units="K",uncertainty_kind="standard_deviation")
    obs=pd.DataFrame(dict(station_id=["aa","bb","cc","dd"],latitude=[30.01,30.04,30.18,30.16],
        longitude=[110.02,110.14,110.11,110.19],time=epoch,value=[280.5,282.6,283.7,285.2],
        unit="K",variable="temperature",split="train",qc_flag="VALID"))
    obs.attrs.update(source_id="actual-measurement-cohort",source_role="measured",
        crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    same=AlgorithmContext((EcoDataBundle(d),), "temperature","continuous",observations=obs,
                          model_constraints={"unit":"K"})
    real=execute(same,A)
    assert real.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["uncertainty_recipe_fingerprint"]
    peer=EcoDataBundle(d.copy(deep=True).assign_attrs(source_id="independent-model-estimate"))
    with pytest.raises(ValueError,match="Missing evidenced output uncertainty"):
        execute(replace(same,sources=(*same.sources,peer)),A,B)
    bad=obs.assign(time=obs.time+pd.Timedelta(minutes=20))
    bad.attrs.update(obs.attrs,time_basis="unknown")
    wrong=replace(same,sources=(*same.sources,peer),observations=bad)
    assert execute(replace(same,observations=bad),A).data.dataset.time.values==epoch.to_datetime64()
    with pytest.raises(ValueError,match="actual verified UTC measured source, support and recipe"):
        execute(wrong,A,B)

    # Declared metric observation coordinates cannot silently be interpreted as
    # WGS84 degrees by a singleton workflow setting or a sidecar.
    projected=obs.copy(deep=True);projected.attrs["crs"]="EPSG:3857"
    mixed=replace(same,sources=(*same.sources,peer),observations=projected,
                  parameters={"observation_crs":"EPSG:4326"})
    with pytest.raises(ValueError,match="actual verified UTC measured source, support and recipe"):
        execute(mixed,A,B)
