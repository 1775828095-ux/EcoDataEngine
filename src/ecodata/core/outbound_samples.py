"""Numerical evidence for external advice only. This is not differential privacy."""
from math import frexp, isfinite, ldexp
from secrets import randbelow


class OrderedMask:
    """One random increasing piecewise-linear map per field and sample batch.

    At each power of two the relative displacement is bounded by 2%.
    Even the closest adjacent anchors satisfy 1.02 < 2 * 0.98.
    Interpolation preserves the same relative bound, with no global sort
    or full-field materialization for streaming exports.
    """
    def __init__(self, relative_limit=0.02):
        self.offsets = {}
        self.relative_limit = relative_limit

    def offset(self, exponent):
        if exponent not in self.offsets:
            step = (randbelow(2**48) + 1) * (self.relative_limit / 2**48)
            self.offsets[exponent] = step if randbelow(2) else -step
        return self.offsets[exponent]

    def __call__(self, value):
        if value == 0:
            return 0.0
        mantissa, exponent = frexp(abs(value))
        weight = 2 * mantissa - 1
        delta = (1 - weight) * 0.5 * self.offset(exponent - 1) + weight * self.offset(exponent)
        try:
            shifted = ldexp(mantissa + delta, exponent)
        except OverflowError:
            return None
        if not isfinite(shifted) or shifted == 0 or shifted == abs(value):
            return None
        return shifted if value > 0 else -shifted


def masked_column(values):
    """Keep positions for paired samples. Withhold an unrepresentable column."""
    distinct = sorted({float(v) for v in values if v is not None and isfinite(v)})
    # Narrow, offset scales (e.g. temperatures in K) also need a range bound.
    limit = 0.02
    if len(distinct) > 1:
        peak = max(abs(distinct[0]), abs(distinct[-1]))
        limit *= min(1.0, (distinct[-1] - distinct[0]) / peak)
    mask = OrderedMask(limit)
    mapped = [mask(v) for v in distinct]
    if None in mapped or any(a >= b for a, b in zip(mapped, mapped[1:])):
        return [None] * len(values)
    table = dict(zip(distinct, mapped))
    return [table.get(v) for v in values]


def sample_summary(values):
    """Summarize only already masked, released values, never the local field."""
    ordered = sorted(values)
    n = len(ordered)
    result = dict(n=n, zeros=ordered.count(0), negative=sum(v < 0 for v in ordered))
    if n >= 4:
        for p in (10, 50, 90):
            rounded = float(f'{ordered[(p*n-1)//100]:.5g}')
            if isfinite(rounded):
                result[f'p{p}'] = rounded
    return result
