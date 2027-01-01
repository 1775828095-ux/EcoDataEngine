"""Smooth spatial and bias corrections for paired daily station data.

Fit scalar coefficients or five knots on the training prefix. Evaluate on
discovery only. No estimate depends on adjacent deployment rows.
"""
import numpy as np

from .pm25_local import BASE
from .pm25_routing import uniform_first


def _inputs(bg, live):
    level = np.maximum(1., .5*(bg+live))
    return dict(level=np.log1p(level), neighbor=np.log1p(live),
                bg=np.log1p(bg), gap=(live-bg)/level), level


def _models(b, live, y, source):
    residual = y-b
    axes, level = _inputs(b, live)
    trimmed = np.minimum(abs(residual), np.quantile(abs(residual), .9))
    typical = float(np.sqrt(np.mean(trimmed**2)))
    if typical <= 0 or not np.isfinite(typical):
        return
    def emit(key, **params):
        for factor in (.15, .45):
            yield (f"pm25_transfer/curve/{key}/{factor}",
                   dict(operation="pm25.station_transfer", parents=[BASE, source],
                        kind="curve", cap=factor*typical, **params))

    # Estimate conditional residual bands locally. Smoothly interpolate the
    # end nearest zero, using zero when the band straddles zero.
    for relative in (False, True):
        r = residual/level if relative else residual
        order = np.argsort(r)
        for axis in ("bg", "gap", "neighbor"):
            x = axes[axis]
            knots = np.quantile(x, [.1, .3, .5, .7, .9])
            if np.any(np.diff(knots) <= 0):
                continue
            width = max(1.e-6, (knots[3]-knots[1])*.6)
            weights = np.exp(-.5*((x[order, None]-knots[None, :])/width)**2)
            cdf = (np.cumsum(weights, axis=0)-.5*weights) / np.maximum(1.e-12, weights.sum(0))
            bounds = np.array([np.interp([.2,.35,.65,.8], f, r[order]) for f in cdf.T])
            for j in (0,1):
                shift = np.maximum(0.,bounds[:, j]) + np.minimum(0.,bounds[:, -1-j])
                for supported in (False, True):
                    yield from emit(f"local/{relative}/{axis}/{j}/{supported}",
                                    axis=axis, relative=relative, spatial=supported,
                                    knots=knots.tolist(), shift=shift.tolist())
    for axis in ("gap", "bg", "level"):
        x = axes[axis]
        center = float(np.median(x))
        spread = max(.01, float(np.std(x)))
        design = np.column_stack([np.ones_like(x), np.clip((x-center)/spread,-2.,2.)])
        for spatial in (True, False):
            direction = live-b if spatial else np.maximum(1., b)
            for relative in (False, True):
                scale = level if relative else np.maximum(.25, abs(direction))
                r = np.sign(direction)*residual/scale
                r = np.clip(r, *np.quantile(r, [.05, .95]))
                coef = np.linalg.solve(design.T@design+2.*np.eye(2), design.T@r)
                err = r - (coef[0]+coef[1]*design[:,1])
                for pct in (.1, .25):
                    yield from emit(f"linear/{axis}/{spatial}/{relative}/{pct}",
                                    axis=axis, center=center, spread=spread, spatial=spatial,
                                    relative=relative, coef=coef.tolist(),
                                    band=np.quantile(err,[pct,1.-pct]).tolist())


def predict(bg, live, rule):
    bg, live = np.asarray(bg, float), np.asarray(live, float)
    if (bg.ndim != 1 or live.shape != bg.shape or not np.isfinite([bg, live]).all()
            or not np.isfinite(rule["cap"]) or rule["cap"] <= 0 or np.any(bg<0) or np.any(live<0)):
        raise ValueError("Invalid PM2.5 transfer curve input")
    axes, level = _inputs(bg, live)
    x = axes[rule["axis"]]
    gap = live-bg
    if "knots" in rule:
        knots, shift = np.asarray(rule["knots"]), np.asarray(rule["shift"])
        if (knots.shape != (5,) or shift.shape != (5,) or not np.isfinite([knots,shift]).all()
                or np.any(np.diff(knots) <= 0)):
            raise ValueError("Invalid PM2.5 transfer knots")
        step = np.interp(x, knots, shift)
        if rule["relative"]:
            step *= level
        if rule["spatial"]:
            step = np.sign(gap)*np.clip(np.sign(gap)*step, 0., abs(gap))
    else:
        low, high = rule["band"]
        a, b = rule["coef"]
        center, spread = rule["center"], rule["spread"]
        if spread <= 0 or low>high or not np.isfinite([low,high,a,b,center,spread]).all():
            raise ValueError("Invalid PM2.5 transfer coefficients")
        direction = gap if rule["spatial"] else np.maximum(1., bg)
        scale = level if rule["relative"] else np.maximum(.25, abs(direction))
        mu = a + b*np.clip((x-center)/spread,-2.,2.)
        step = np.maximum(0., mu+low)
        if not rule["spatial"]:
            step += np.minimum(0., mu+high)
        step = np.sign(direction)*np.clip(step*scale, -abs(direction), abs(direction))
    return np.maximum(0., bg + np.clip(step, -rule["cap"], rule["cap"]))


def nominate(axes, calibration, bg, live, y, days, train, budget, margin, wins, peak, log):
    """A single discovery nomination penalised by the worst period and worst days."""
    recipes = dict(_models(*calibration["direction_fit"][:3], calibration["live"]))
    if not recipes:
        return None
    ix = np.flatnonzero(train)
    ix = ix[np.argsort(days[ix])]
    if len(ix) < 2*budget.min_leaf_samples:
        return None
    values = np.stack([predict(bg[ix], live[ix], rule) for rule in recipes.values()])
    def score(rows):
        select = ix[rows]
        base = abs(bg[select] - y[select])
        errors = abs(values[:, rows]-y[select])
        gain = base-errors
        rmse = np.sqrt(np.mean(errors**2, axis=1))
        scale = np.sqrt(np.mean(base**2))
        safe = np.all(-gain <= peak*np.maximum(base, scale), axis=1)
        ok = safe & (rmse < (1.-margin)*scale) & (np.mean(gain>=0.,axis=1) >= wins)
        tail = np.sort(np.maximum(-gain, 0.),axis=1)[:, -int(np.ceil(len(rows)/10)):]
        balance = (gain.sum(1)-gain.max(1))/(len(rows)-1) - tail.mean(1)
        return balance, ok, rmse

    all_rows = np.arange(len(ix))
    full, ok, loss = score(all_rows)
    early = score(all_rows[:len(ix)//2])[0]
    late = score(all_rows[len(ix)//2:])[0]
    allowed = (full > 0) & ok & (early>=0) & (late>=0)
    log["curves"] = dict(tested=len(recipes), stable=int(allowed.sum()))
    if not allowed.any():
        return None
    ranking = full+np.minimum(early,late)-loss
    best = int(np.argmax(np.where(allowed, ranking, -np.inf)))
    key = list(recipes)[best]
    screen = uniform_first(axes.iloc[ix], {BASE:bg[ix], key:values[best]}, y[ix], days[ix],
                           BASE, budget, margin, wins, peak)
    log["curves"]["screen"] = screen
    if screen["candidate"] != key:
        return None
    return (None,None,key,key), {BASE:bg, key:predict(bg,live,recipes[key])}, {key:recipes[key]}
