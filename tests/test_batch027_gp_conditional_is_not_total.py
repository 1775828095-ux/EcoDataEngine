"""A GP's latent residual standard deviation is not a total forecast error."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from test_gp_residual import case

G=dict(id="gp",algorithm="fusion.gp_residual",parents=["source:0"],parameters={})
W=dict(id="weight",algorithm="fusion.uncertainty_weighted",parents=["gp","source:1"],
       parameters={"uncertainty_variable":"residual_gp_std"})


def run(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def test_actual_gp_conditional_diagnostic_cannot_drive_inverse_variance_even_though_finite():
    c=case()
    d=c.sources[0].dataset.copy(deep=True).assign_attrs(source_id="actual-gp-model")
    d.v.attrs.update(spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
    setup=replace(c,sources=(EcoDataBundle(d),))
    gp=run(setup,G)
    assert np.isfinite(gp.residual_gp_std).all()
    assert "excludes background" in gp.residual_gp_std.attrs["uncertainty_scope"]
    r=np.random.default_rng(273)
    peer=d.copy(deep=True).assign_attrs(source_id="separate-independent-carried-model")
    peer.v.values[:]=10+r.normal(0,.62,peer.v.shape)
    peer["residual_gp_std"]=xr.full_like(peer.v,.62)
    peer.residual_gp_std.attrs.update(units="ug m-3",uncertainty_kind="standard_deviation")
    case_with_peer=replace(setup,sources=(setup.sources[0],EcoDataBundle(peer)))
    with pytest.raises(ValueError,match="excludes background and parameter errors"):
        run(case_with_peer,G,W)
