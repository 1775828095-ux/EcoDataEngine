"""Training-only wet-day calibration and paired hydrological diagnostics."""
import numpy as np


def amount(variable, semantics):
    return semantics == 'accumulation' and variable.casefold() in {
        'precipitation', 'precipitation_amount', 'lwe_thickness_of_precipitation_amount',
        'rainfall', 'rainfall_amount', 'prcp', 'precip'}


def fit_occurrence(training, state):
    """Minimize balanced dry/wet error over distinct retained source levels."""
    x = training.background.to_numpy(float)
    y = training.observed.to_numpy(float)
    if not np.isfinite([x, y]).all() or (x < 0).any() or (y < 0).any():
        return
    wet = y > 0
    if min(wet.sum(), (~wet).sum()) < 3:
        return
    levels, index = np.unique(x, return_inverse=True)
    dry_count = np.bincount(index, weights=~wet, minlength=len(levels))
    wet_count = np.bincount(index, weights=wet, minlength=len(levels))
    skill = np.cumsum(dry_count) / dry_count.sum() - np.cumsum(wet_count) / wet_count.sum()
    i = int(skill.argmax())
    if i == len(levels)-1 or skill[i] <= np.finfo(float).eps:
        return
    cutoff = levels[i] + (levels[i+1]-levels[i])/2
    retained = x > cutoff
    if retained.sum() < 3:
        return
    state['dry_cutoff'] = float(cutoff)
    state['wet_scale'] = float(y.sum()/x[retained].sum())


def diagnostics(predicted, reference):
    a = np.asarray(predicted, float).reshape(-1)
    b = np.asarray(reference, float).reshape(-1)
    if a.shape != b.shape or not len(a) or not np.isfinite([a,b]).all():
        raise ValueError('Complete paired precipitation series required')
    wet = a > 0
    actual = b > 0
    def dry_run(mask):
        return int(np.diff(np.r_[-1, np.flatnonzero(mask), len(mask)]).max()-1)
    return dict(occurrence_errors=int((wet != actual).sum()),
                false_wet=int((wet & ~actual).sum()), missed_wet=int((~wet & actual).sum()),
                dry_spell_error=abs(dry_run(wet)-dry_run(actual)),
                total_error=float(abs(a.sum()-b.sum())), peak_error=float(abs(a.max()-b.max())))


def review_response(candidate, background, references, variable):
    report = {}
    for stage, ref in zip(('selection','confirmation'), references):
        def evaluate(ds):
            values = ds[variable].sel(time=ref.time).transpose(*ref.dims)
            return diagnostics(values, ref)
        new, old = evaluate(candidate), evaluate(background)
        report[stage] = dict(candidate=new, baseline=old,
                             passed=new['occurrence_errors'] <= old['occurrence_errors'])
    return report


def enforce_response(gate, candidate, background, references, variable):
    response = review_response(candidate, background, references, variable)
    gate['precipitation_response'] = response
    if (gate['recommended'] or gate.get('candidate_trial_available') or gate.get('status') == 'TRIAL_AVAILABLE') and not all(
            v['passed'] for v in response.values()):
        gate.update(status='PRECIPITATION_OCCURRENCE_DEGRADED', recommended=False,
                    decision='KEEP_BASELINE', candidate_trial_available=False, accuracy_recommended=False)
