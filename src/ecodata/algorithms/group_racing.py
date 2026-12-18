"""Paired comparisons on disjoint discovery rows. No validation or confirmation labels."""
import numpy as np


# One initial look and at most three doublings. Only the sample size changes.
MAX_LOOKS = 4
TIE = 1e-6  # same absolute RMSE tie as _best_candidate_on_mask


class WindowPrediction:
    """Evaluate a graph once per requested frame and retain only its sampled pixels."""
    def __init__(self, frames, evaluate):
        self.frames = frames
        self.evaluate = evaluate
        self.values = np.empty(len(frames), dtype=float)
        self.shape = self.values.shape
        self.offsets = np.r_[0, np.cumsum(np.bincount(frames))]
        self.done = set()

    def __getitem__(self, index):
        frames = self.frames[index]
        for frame in ([frames] if np.isscalar(frames) else np.unique(frames)):
            if frame in self.done:
                continue
            values = self.evaluate(int(frame))
            if not np.isfinite(values).all():
                raise ValueError("分组候选在所需的网格样本上缺少有效输出")
            self.values[self.offsets[frame]:self.offsets[frame+1]] = values
            self.done.add(frame)
        return self.values[index]


def _queue(pool, initial, blocks, seed):
    """One row per unseen block first, then cycle through the least sampled blocks."""
    pending = np.random.default_rng(seed).permutation(np.flatnonzero(pool & ~initial))
    if not len(pending):
        return pending
    existing = blocks[initial]
    _, codes = np.unique(np.concatenate([existing, blocks[pending]]), return_inverse=True)
    count = np.bincount(codes[:len(existing)], minlength=codes.max() + 1)
    priority = np.empty(len(pending), dtype=int)
    for j, code in enumerate(codes[len(existing):]):
        priority[j] = count[code]
        count[code] += 1
    return pending[np.argsort(priority, kind="stable")]


def sample_group(predictions, truth, blocks, pool, initial, budget, seed, margin):
    """Choose a prefix of a seeded block-balanced queue. All candidates see every row."""
    if (initial & ~pool).any():
        raise ValueError("Initial rows must belong to this discovery group")
    ix = np.flatnonzero(initial)
    original = len(ix)
    batches, history = [], []
    queue = None
    start = 0
    for step in range(MAX_LOOKS):
        new = ix[start:]
        residuals = np.column_stack([np.asarray(p[new], float) for p in predictions.values()])
        residuals -= truth[new, None]
        if not np.isfinite(residuals).all():
            raise ValueError("Incomplete paired discovery scores")
        batches.append(residuals ** 2)
        _, codes = np.unique(blocks[ix], return_inverse=True)
        counts = np.bincount(codes)
        history.append(dict(rows=len(ix), blocks=len(counts)))
        if len(ix) >= budget.min_leaf_samples and len(counts) >= budget.min_independent_units:
            # The sensitivity check is only a stopping rule. Never return an
            # algorithm ID, a filtered candidate set or an acceptance decision.
            sums = np.zeros((len(counts), len(predictions)))
            np.add.at(sums, codes, np.concatenate(batches))
            per_block = np.sqrt(sums / counts[:, None])
            if np.all(np.ptp(per_block, axis=1) <= TIE):
                reason = "practical_tie"
                break
            if len(counts) >= 4:
                total = sums.sum(axis=0)
                left_out = np.sqrt(np.maximum(total - sums, 0) / (len(ix) - counts[:, None]))
                best = int(total.argmin())
                others = np.delete(left_out, best, axis=1)
                if np.all(left_out[:, best, None] + TIE < (1 - margin) * others):
                    reason = "insensitive_to_one_block"
                    break
        if len(ix) == pool.sum():
            reason = "pool_exhausted"
            break
        if step == MAX_LOOKS - 1:
            reason = "budget_exhausted"
            break
        if queue is None:
            queue = _queue(pool, initial, blocks, seed)
        start = len(ix)
        take = max(start, budget.min_leaf_samples - start)
        ix = np.concatenate((ix, queue[:take]))
        queue = queue[take:]
    return ix, dict(reason=reason, rounds=history, rows=len(ix), added=len(ix) - original)
