"""QA weighted source-spread is not absolute predictive uncertainty."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_workflow_quality_observation_evidence import example

QA=dict(id="qa",algorithm="fusion.quality_aware",parents=["source:0","source:1"],parameters={})
WEIGHT=dict(id="w",algorithm="fusion.uncertainty_weighted",parents=["qa","source:2"],parameters={})


def execute(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def test_quality_aware_spread_cannot_be_reused_as_total_and_rerunning_recipe_changes_receipt():
    c=example()
    rows=c.observations.loc[c.observations.split!="test"].copy()
    rows["station_id"]=[f"confirmed-QA-location-{i}" for i in range(len(rows))]
    rows["variable"]="pm25"
    rows.attrs.update(source_id="independent-gauge-cohort",source_role="measured")
    bundles=[]
    for i,b in enumerate(c.sources):
        d=b.dataset.copy(deep=True).assign_attrs(source_id=f"source-independence-{i}")
        d.pm25.attrs.update(physical_variable="pm25",spatial_semantics="grid_estimate",
                            temporal_semantics="instantaneous",time_basis="UTC")
        bundles.append(EcoDataBundle(d))
    c=replace(c,sources=tuple(bundles),observations=rows,
              parameters={**c.parameters,"require_verified_quality_observations":True})
    a=execute(c,QA)
    assert np.isfinite(a.data.dataset.fusion_uncertainty).all()
    changed=execute(replace(c,parameters={**c.parameters,"rmse_floor":.09}),QA)
    def key(r):return r.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["uncertainty_recipe_fingerprint"]
    assert key(a)!=key(changed)
    peer=a.data.dataset[["pm25"]].copy(deep=True)
    peer.attrs.update(source_id="third independent modeled source");peer.attrs.pop("fusion_method")
    peer["fusion_uncertainty"]=xr.full_like(peer.pm25,1.)
    peer.fusion_uncertainty.attrs.update(units=peer.pm25.attrs["units"],uncertainty_kind="standard_deviation")
    cc=replace(c,sources=(*c.sources,EcoDataBundle(peer)))
    with pytest.raises(ValueError,match="Weighted QA source spread is not total"):
        execute(cc,QA,dict(WEIGHT,parameters={"uncertainty_variable":"fusion_uncertainty"}))
