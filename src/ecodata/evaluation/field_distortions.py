"""Controlled stress tests on finite, nonnegative (..., level, y, x) fields."""
import numpy as np

SCENARIOS = ('uniform', 'gradient', 'hotspot', 'nonlinear', 'vertical', 'combined')


def distort(field, scenario, *, strength, seed):
    a = np.asarray(field, dtype=float)
    if a.ndim < 3 or not a.size or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Expected finite nonnegative fields with level, y and x axes')
    if scenario not in SCENARIOS or not 0 < strength < 1:
        raise ValueError('Unknown scenario or invalid fractional distortion')
    z, y, x = np.ogrid[tuple(slice(-1,1,complex(0,n)) for n in a.shape[-3:])]
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2*np.pi)
    cx, cy = rng.uniform(-.6,.6,2)
    terms = dict(uniform=1., gradient=(np.cos(angle)*x+np.sin(angle)*y)/np.sqrt(2),
                 hotspot=np.exp(-((x-cx)**2+(y-cy)**2)/.1), vertical=z)
    scale = np.mean(a)
    terms['nonlinear'] = (a-scale)/(a+scale) if scale else 0.
    effect = (sum(terms[k] for k in ('gradient','hotspot','vertical','nonlinear'))/4
              if scenario=='combined' else terms[scenario])
    return a*(1+strength*effect)
