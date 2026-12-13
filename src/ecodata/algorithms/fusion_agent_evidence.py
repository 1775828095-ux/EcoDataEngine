"""Bounded statistics over a retained development input, with no holdout handles."""
import numpy as np
from ecodata.core.outbound_samples import masked_column

TOOLS = {
    "pairing": "共同配对数、偏差、绝对误差和相关性",
    "time_support": "时间标签交集、采样频率和已声明的累计窗口",
    "spatial_coverage": "共同覆盖率、分区有效点数",
    "residual_relation": "配对差值与坐标或已登记辅助量的关系",
}
CHECK_LIMIT = 6


class Evidence:
    def __init__(self, values, xy, clocks, windows, auxiliaries=(), *, auxiliary_metadata=None):
        self.values = {key: np.asarray(a, float) for key, a in values.items()}
        self.xy = np.asarray(xy, float)
        self.clocks = clocks
        self.windows = windows
        self.aux = dict(auxiliaries)
        self.auxiliary_metadata = auxiliary_metadata or {}
        self.results = {}

    def spec(self):
        return dict(checks=TOOLS, sources=list(self.values), auxiliary_ids=list(self.aux),
                    auxiliaries=self.auxiliary_metadata,
                    request_schema={"id": "one of checks", "sources": ["left ID", "right ID"]})

    def sample(self, count=24):
        # Evenly spaced paired input rows, preserving missingness without sending coordinates.
        size = next(iter(self.values.values())).size
        if not size:
            return []
        indices = np.linspace(0, size - 1, min(size, count), dtype=int)
        columns = {key: masked_column(v.flat[indices]) for key, v in self.values.items()}
        return [dict(sample=i+1, values={key: column[i] for key, column in columns.items()})
                for i in range(len(indices))]

    def inventory(self):
        return {key: dict(total=int(value.size), finite=int(np.isfinite(value).sum()),
                          spatial_positions=len(self.xy), time_labels=len(self.clocks.get(key, ())),
                          temporal_support=self.windows.get(key))
                for key, value in self.values.items()}

    def inspect(self, requests):
        feedback = []
        for request in requests[:CHECK_LIMIT]:
            key = self.check_key(request)
            if key is None:
                feedback.append(dict(status="INVALID_CHECK"))
            elif key in self.results:
                feedback.append(dict(status="CACHED_CHECK", id=key[0], sources=list(key[1:])))
            elif len(self.results) >= CHECK_LIMIT:
                feedback.append(dict(status="CHECK_BUDGET_EXHAUSTED"))
            else:
                self.results[key] = self.calculate(request)
                feedback.append(dict(status="EVIDENCE_RETURNED", id=key[0], sources=list(key[1:])))
        return dict(results=list(self.results.values()), feedback=feedback,
                    remaining_checks=CHECK_LIMIT-len(self.results))

    def check_key(self, request):
        if not isinstance(request, dict):
            return None
        action, pair = request.get("id"), request.get("sources")
        if (isinstance(action, str) and action in TOOLS and isinstance(pair, list)
                and len(pair) == 2 and all(isinstance(key, str) and key in self.values for key in pair)
                and pair[0] != pair[1]):
            return action, *pair
        return None

    def calculate(self, request):
        key = self.check_key(request)
        if key is None:
            return dict(status="invalid_request", scope="approved tools and bound sources only")
        action, *pair = key
        base = dict(id=action, sources=pair, scope="retained training only")
        if action == "time_support":
            a, b = (self.clocks.get(key, ()) for key in pair)
            windows = [self.windows.get(key) for key in pair]
            return dict(base, labels=[len(a), len(b)], shared_labels=len(set(a) & set(b)),
                        temporal_support=windows,
                        windows_consistent=(windows[0]["bounds_digest"] == windows[1]["bounds_digest"]
                            if all(w and w.get("bounds_digest") for w in windows) else None))
        left, right = (self.values[key] for key in pair)
        valid = np.isfinite(left) & np.isfinite(right)
        size, n = left.size, int(valid.sum())
        if action == "spatial_coverage":
            xy = self.xy
            if len(xy):
                quadrant = (xy[:, 0] >= np.median(xy[:, 0])).astype(int) + 2*(xy[:, 1] >= np.median(xy[:, 1]))
                groups = [dict(region=i, paired=int(valid[..., quadrant == i].sum()),
                               available=int(valid[..., quadrant == i].size)) for i in range(4)]
            else:
                groups = []
            return dict(base, count=n, eligible=size, coverage=n/size if size else None, regions=groups)
        if not n:
            return dict(base, status="no_pairs", count=0)
        delta = (left-right)[valid]

        def corr(a, b):
            if len(a) < 3 or not np.ptp(a) or not np.ptp(b):
                return None
            result = float(np.corrcoef(a, b)[0, 1])
            return round(result, 4) if np.isfinite(result) else None

        if action == "pairing":
            return dict(base, count=n, eligible=size, bias=float(delta.mean()),
                        MAE=float(np.abs(delta).mean()), correlation=corr(left[valid], right[valid]))
        columns = {"x": np.broadcast_to(self.xy[:, 0], left.shape),
                   "y": np.broadcast_to(self.xy[:, 1], left.shape), **self.aux}
        associations = {}
        for key, value in columns.items():
            mask = valid & np.isfinite(value)
            associations[key] = dict(count=int(mask.sum()), correlation=corr((left-right)[mask], value[mask]))
        return dict(base, count=n, association="left minus right; correlations are descriptive", variables=associations)
