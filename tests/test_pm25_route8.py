"""Remote partition failures must not change the PM discovery cohort."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as regimes, pm25_local
from ecodata.desktop import service
from ecodata.desktop.recommendations import recommend_regime_plan


class Captured(Exception):
    pass


@pytest.mark.parametrize("route", ["offline", "failed", "online", "bound", "other"])
def test_pm_discovery_routing(monkeypatch, route):
    day = np.arange(180)
    frame = pd.DataFrame({"background": day + 1., "month": day // 30 + 1,
                          "pm25_source_delta": np.ones(len(day))})
    # The routing tests exercise the branch *after* a real discovery
    # alert. A uniformly worse challenger should never reach this branch.
    pred = {"original_background": day + 2., "guarded": day + 1. + 2. * (day % 6 == 0)}
    calls, rows = [], []
    leaf = {"node_id": "user", "candidate_id": "original_background"}

    def send(*args, **kwargs):
        calls.append(True)
        if route in ("failed", "other"):
            raise TimeoutError("no network")
        return {"tree": leaf}

    def split(x, predictions, truth, blocks, budget):
        rows.append(blocks)
        assert "month" not in x and not np.any(blocks >= 140)
        np.testing.assert_array_equal(truth, blocks + 1.)
        return dict(leaf, node_id="local")

    def capture(x, *args, proposed_tree, **kwargs):
        assert ("month" in x) == (route in ("bound", "other"))
        actual = proposed_tree.node_id if proposed_tree else None
        assert actual == {"offline":"local", "failed":"local", "bound":"user",
                          "online":"user", "other":None}[route]
        raise Captured

    monkeypatch.setattr(service, "preview", lambda payload: SimpleNamespace(digest="test"))
    monkeypatch.setattr(service, "send", send)
    monkeypatch.setattr(pm25_local, "propose_split", split)
    monkeypatch.setattr(regimes, "refine_proposed_groups", lambda tree, *a, **k: (tree, []))
    monkeypatch.setattr(regimes, "run_dynamic_regime_workflow", capture)
    with pytest.raises(Captured):
        recommend_regime_plan(frame, pred, day + 1., day,
                              variable="pm10" if route == "other" else "pm25",
                              task_id="paired_fusion", confirmation_mask=day >= 140,
                              refine_groups=True, station_controls={},
                              initial_classification=leaf if route == "bound" else None,
                              on_request=None if route in ("offline", "bound") else lambda _: None)
    assert len(rows) == int(route in ("offline", "failed"))
    assert len(calls) == int(route in ("online", "failed", "other"))
