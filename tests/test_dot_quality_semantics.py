"""Verified quality fusion must not fit incompatible observations of identical units."""
import numpy as np
import pytest

from ecodata.algorithms.quality_aware import QualityAwareFusionPlugin
from test_batch029_qa_native_nearest_snapshot import fixture


@pytest.mark.parametrize("conflict", ["model_cf", "observed", "validation_only", "table_cf"])
def test_known_qa_conflict_blocks_fit(conflict):
    ctx = fixture()
    if conflict == "model_cf":
        ctx.sources[1].dataset.pm25.attrs["standard_name"] = "mass_concentration_of_pm10_ambient_aerosol_particles_in_air"
    elif conflict == "table_cf":
        ctx.observations.attrs["standard_name"] = "PM10"
    elif conflict == "observed":
        ctx.observations["variable"] = "pm10"
    else:
        ctx.observations.loc[ctx.observations.split == "validation", "variable"] = "pm10"
    plugin = QualityAwareFusionPlugin()
    check = plugin.compatibility(ctx)
    assert not check.eligible
    assert any("physical quantities conflict" in msg for msg in check.reasons)


@pytest.mark.parametrize("alias", ["PM2.5", "PM2P5 mass concentration", "campaign_specific_descriptor"])
def test_qa_compatible_alias_or_unknown_does_not_change_estimate(alias):
    ctx = fixture()
    plugin = QualityAwareFusionPlugin()
    expected = plugin.run(ctx).data.dataset.pm25
    ctx.sources[1].dataset.pm25.attrs["standard_name"] = "mass_concentration_of_pm2p5_ambient_aerosol_particles_in_air"
    ctx.observations["variable"] = alias
    assert plugin.compatibility(ctx).eligible
    np.testing.assert_array_equal(plugin.run(ctx).data.dataset.pm25, expected)
