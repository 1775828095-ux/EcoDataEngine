"""Keep the station study's predeclared diagnostic axes for comparability."""
from .uniform_routing import uniform_first as _route

AXES = ("pollutant_level", "pm25_source_delta", "pm25_source_gap", "temporal_change")


def uniform_first(features, predictions, truth, blocks, base, budget, margin, wins, peak):
    return _route(features, predictions, truth, blocks, base, budget, margin, wins, peak, axes=AXES)
