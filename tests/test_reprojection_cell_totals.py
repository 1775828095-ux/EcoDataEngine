"""Nearest/bilinear warps cannot preserve grid-cell masses or counts."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.bridges import CRSReprojectBridge
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.port_contracts import KIND_RECTILINEAR, PortSpec, PortState, suggest_bridge_sequence
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.fusion.alignment import reproject_fields


def context(attrs=None, kind="continuous"):
    source = xr.Dataset({"co": (("y","x"),np.arange(1.,10.).reshape(3,3),{"units":"kg", **(attrs or {})})},
                        coords={"x":[500.,1500.,2500.], "y":[500.,1500.,2500.]}, attrs={"crs":"EPSG:6933"})
    return AlgorithmContext((EcoDataBundle(source),),"co",kind,parameters={"target_crs":"EPSG:4326"})


@pytest.mark.parametrize("attrs,kind", [
    ({"spatial_semantics":"cell_total"},"continuous"), ({},"cell_total"), ({"data_kind":"integer_count"},"continuous"),
    ({"cell_methods":"time: mean area: sum"},"continuous"), ({"cell_methods":"y: x: sum time: sum"},"continuous")
])
@pytest.mark.parametrize("kernel", ["nearest","bilinear"])
def test_declared_totals_cannot_enter_nonconservative_warp(attrs,kind,kernel):
    ctx = context(attrs,kind)
    ctx = replace(ctx,parameters=dict(ctx.parameters,resampling=kernel))
    bridge = CRSReprojectBridge()
    assert not bridge.compatibility(ctx).eligible
    with pytest.raises(SchemaError,match="conservative allocation"):
        bridge.run(ctx)
    state=PortState.from_context(ctx)[0]
    port=PortSpec(name="field",accepted_kinds=(KIND_RECTILINEAR,))
    assert not suggest_bridge_sequence(state,port,target_crs="EPSG:4326")


def test_density_and_temporal_accumulation_remain_valid_for_reprojection():
    ctx = context({"units":"kg m-2","spatial_semantics":"cell_mean","cell_methods":"time: sum (interval: 1 day)"})
    bridge = CRSReprojectBridge()
    assert bridge.compatibility(ctx).eligible
    result = bridge.run(ctx).data.dataset
    assert result.co.attrs["units"] == "kg m-2"
    assert np.isfinite(result.co).any()


def test_shared_raster_warp_returns_unchanged_grid_but_rejects_resampling_extensive_fields():
    ds = context({"spatial_semantics":"cell_total"}).sources[0].dataset.rename(y="lat",x="lon")
    preserved, step = reproject_fields(ds,ds,("co",),"nearest")
    assert step is None and ds.identical(preserved)
    target = ds.assign_coords(lon=ds.lon + 80)
    with pytest.raises(SchemaError, match="conservative allocation"):
        reproject_fields(ds,target,("co",),"nearest")
