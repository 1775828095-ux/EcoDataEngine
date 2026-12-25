"""Paired diagnostics, never used to select an algorithm or retune a threshold."""
import numpy as np
import pandas as pd

from swat_impact import monthly
from swat_results import metrics

KEY = ["huc", "site"]
EPS = 1.e-9


def _same(left, right, tol=2.e-9):
    if not np.allclose(left, right, rtol=0., atol=tol, equal_nan=False):
        raise ValueError("Inconsistent paired flow, peak or timing evidence")


def _indexed(rows, names):
    if rows[KEY].isnull().any().any() or rows.duplicated(KEY).any():
        raise ValueError("Missing or duplicate gauge binding")
    frame = rows.set_index(KEY)[names].sort_index()
    if not frame.index.get_level_values("huc").is_unique:
        raise ValueError("Multiple gauges per case")
    return frame


def joint_effects(scores, exposures, comparisons):
    """Audit sign and timing independently of the published comparison table."""
    columns = ["n","rmse","observed_peak_day","observed_peak_m3s","peak_day","peak_m3s",
               "peak_error_m3s","peak_lag_days"]
    groups = {arm:_indexed(scores.loc[scores.arm.eq(arm)],columns)
              for arm in ("single","candidate","delivered")}
    single, candidate, delivered = groups.values()
    effects = _indexed(comparisons.loc[comparisons.control.eq("single")],
                       ["rain_class","delta_rain_proxy_mm","delta_rmse","delta_abs_peak_error","delta_abs_lag"]).copy()
    exposure = _indexed(exposures, ["exposure","upstream","changed_flow_days","eligible","eligible_flow_changes"])
    if single.empty or any(not frame.index.equals(single.index)
                           for frame in (candidate, delivered, effects, exposure)):
        raise ValueError("Unmatched paired gauges")
    for table in groups.values():
        if (table.isna().any().any() or not np.isfinite(table.select_dtypes("number")).all().all()
                or (table[["rmse","observed_peak_m3s","peak_m3s"]] < 0).any().any()
                or not table.n.eq(exposure.eligible).all() or (table.n < 2).any()
                or not table.observed_peak_day.eq(single.observed_peak_day).all()):
            raise ValueError("Incompatible observations or metrics")
        _same(table.observed_peak_m3s, single.observed_peak_m3s)
        _same(table.peak_error_m3s, table.peak_m3s-table.observed_peak_m3s)
        days = pd.to_datetime(table.peak_day) - pd.to_datetime(table.observed_peak_day)
        _same(table.peak_lag_days, days.dt.days, 0.)
    effects = exposure.join(effects)
    _same(effects.delta_rmse, delivered.rmse-single.rmse)
    _same(effects.delta_abs_peak_error, delivered.peak_error_m3s.abs()-single.peak_error_m3s.abs())
    _same(effects.delta_abs_lag, delivered.peak_lag_days.abs()-single.peak_lag_days.abs(), 0.)
    effects["relative_rmse_pct"] = 100 * effects.delta_rmse / single.rmse.where(single.rmse.gt(0))
    for arm in ("candidate","delivered"):
        change = groups[arm].rmse - single.rmse
        effects["class_"+arm] = np.select([change.abs().lt(EPS),change.lt(0)],["tie","better"],default="worse")
    if (effects.upstream.eq(0) & effects.changed_flow_days.gt(0)).any():
        raise ValueError("Unexpected response without upstream changes")
    effects["flow_worse"] = effects.class_delivered.eq("worse")
    effects["peak_worse"] = effects.delta_abs_peak_error.ge(EPS)
    effects["timing_worse"] = effects.delta_abs_lag.gt(0)
    effects["joint_gain"] = (effects.upstream.gt(0) & effects.eligible_flow_changes.gt(0)
                             & effects.rain_class.eq("better") & effects.class_delivered.eq("better")
                             & ~effects.peak_worse & ~effects.timing_worse)
    return effects.reset_index()


def high_flow_check(work, scores):
    """Compare both arms on identical observed high-flow days, for diagnosis only."""
    frames = []
    for (huc,site), group in scores.groupby(KEY):
        data = pd.read_csv(work/"swat"/huc/"pairs.csv",parse_dates=["date"],index_col="date")
        monthly(data)
        valid = data.loc[data.eligible.eq(1)]
        # Post-run descriptive subset, never a delivery threshold.
        cutoff = valid.observed.quantile(.90)
        high = valid.observed.ge(cutoff)
        sq = valid[["single","candidate","delivered"]].sub(valid.observed,axis=0).pow(2)
        for arm in sq:
            record, = group.loc[group.arm.eq(arm)].to_dict("records")
            result = metrics(valid.observed,valid[arm])
            for key, value in result.items():
                if isinstance(value,str):
                    if value != record[key]:
                        raise ValueError("Daily peak date mismatch")
                else:
                    _same(value,record[key],tol=1.e-8)
            frames.append(dict(huc=huc,site=site,arm=arm,high_days=int(high.sum()),p90_m3s=cutoff,
                               high_rmse=np.sqrt(sq.loc[high,arm].mean()),
                               other_rmse=np.sqrt(sq.loc[~high,arm].mean()),
                               delta_high_sse=(sq[arm]-sq.single)[high].sum(),
                               delta_other_sse=(sq[arm]-sq.single)[~high].sum(),
                               observed_peak_day_error=np.sqrt(sq.loc[valid.observed.idxmax(),arm])))
    return pd.DataFrame(frames)


def write_diagnostics(summary, output, work=None):
    def read(name):
        return pd.read_csv(summary/(name+".csv"), dtype={"huc":str,"site":str})
    scores = read("metrics")
    table = joint_effects(scores, read("exposure"), read("rain_vs_flow"))
    counts = pd.crosstab(table.class_candidate,table.class_delivered)
    outcomes = {"joint_effects":table, "review_transitions":counts.reset_index()}
    if work is not None:
        outcomes["high_flows"] = high_flow_check(work, scores)
    output.mkdir(parents=True,exist_ok=True)
    for name, frame in outcomes.items():
        frame.to_csv(output/(name+".csv"), index=False, float_format="%.9f",lineterminator="\n")
    print(counts.to_string())
    print("Upstream changed:", int(table.upstream.gt(0).sum()), "paired gains without peak/lag regression:",
          int(table.joint_gain.sum()))
