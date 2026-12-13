"""A same-label scalar coordinate cannot substitute for physical station equality."""
import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from test_batch025_extreme_preserve_roles_and_real_fallback import E, W, V, data, execute, node, verify_seal


def test_true_extreme_daily_model_blend_requires_distinct_peers_and_one_actual_station():
    app, prior, independent, peer = data()
    a = node("a", E, ["source:0"])
    b = node("b", W, ["a", "source:1"], primary_index=0, primary_share=.72)
    model, _ = execute([a], [app], prior, independent)
    fused, result = execute([a,b], [app,peer], prior, independent)
    np.testing.assert_allclose(fused[V], .72*model[V] + .28*peer[V], atol=1e-12)
    assert verify_seal(fused,app)
    for wrong, reason in [
        (peer.assign_attrs(source_id=app.attrs["source_id"]), "distinct model source identities"),
        (peer.assign_coords(lat=30.43), "same station ID and physical location"),
        (peer.assign_attrs(station_id="other",entity_id="other"), "same station ID and physical location"),
    ]:
        with pytest.raises(DAGError, match=reason):
            execute([a,b], [app,wrong], prior, independent)
