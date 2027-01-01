"""Bounded discovery-only proposals for an actual desktop graph executor."""
from copy import deepcopy

import numpy as np

from ecodata.algorithms.dynamic_regime_selection import summarize_observable_features
from ecodata.algorithms.registered_graph import graph_signature
from ecodata.core.exceptions import EcoDataError


def unary(op, **parameters):
    return dict(nodes=[dict(id="op", algorithm=op, parents=["source:0"], parameters=parameters)], output="op")


def grid_seeds():
    for i in (0,1):
        for share in (.65,.85):
            yield dict(nodes=[dict(id="f", algorithm="fusion.primary_weighted_mean",
                parents=["source:0","source:1"], parameters=dict(primary_index=i,primary_share=share))],output="f")


def grid_family_seeds():
    """Interleave distinct registered topologies before repeating a weight."""
    yield next(grid_seeds())
    yield dict(nodes=[dict(id="detail",algorithm="fusion.wavelet_detail_transfer",
        parents=["source:0","source:1"],parameters=dict(wavelet_level=1,detail_index=1,detail_strength=.5))],
        output="detail")
    yield dict(nodes=[dict(id="guide",algorithm="fusion.guided_filter",parents=["source:0","source:1"],
        parameters=dict(guide_index=1,radius_pixels=1,relative_eps=.001))],output="guide")
    for op,params in (("spatial.median_filter",{}),("spatial.wavelet_lowpass",dict(wavelet_level=1)),
                      ("spatial.denoise_tv",dict(noise_multiplier=1.)),
                      ("spatial.denoise_bilateral",dict(noise_multiplier=1.,sigma_spatial_pixels=2.))):
        yield dict(nodes=[dict(id="filter",algorithm=op,parents=["source:1"],parameters=params),
            dict(id="blend",algorithm="fusion.primary_weighted_mean",parents=["source:0","filter"],
                 parameters=dict(primary_index=0,primary_share=.65))],output="blend")
    yield from list(grid_seeds())[1:]


def station_seeds(nonnegative):
    for name in ("bias.prior_series_affine","bias.prior_series_ratio","bias.xsdba_scaling",
                 "bias.prior_series_monthly_ratio","bias.xsdba_eqm","bias.xsdba_qdm","bias.xsdba_dqm"):
        if not nonnegative and name.endswith("ratio"):
            continue
        yield unary(name)


def variants(graphs, positive):
    """Mutate parameters, replace a compatible node or extend the output chain."""
    for source in graphs:
        if not source["nodes"]:
            continue
        graph = deepcopy(source)
        last = graph["nodes"][-1]
        if positive and last["algorithm"]!="constraint.series_nonnegative" and len(graph["nodes"])<8:
            extra = dict(id="limit",algorithm="constraint.series_nonnegative",parents=[graph["output"]],parameters={})
            yield dict(nodes=graph["nodes"]+[extra],output="limit")
        for i,node in enumerate(graph["nodes"]):
            op = node["algorithm"]
            if op=="fusion.primary_weighted_mean":
                for share in (.55,.75,.95):
                    option = deepcopy(graph)
                    option["nodes"][i]["parameters"]["primary_share"] = share
                    yield option
            if op in ("bias.prior_series_affine","bias.prior_series_ratio","bias.xsdba_scaling"):
                for name in ("bias.prior_series_affine","bias.prior_series_ratio","bias.xsdba_scaling"):
                    if op!=name and (positive or not name.endswith("ratio")):
                        option = deepcopy(graph)
                        option["nodes"][i].update(algorithm=name,parameters={})
                        yield option
            if op=="fusion.wavelet_detail_transfer":
                for i_detail in (0,1):
                    option=deepcopy(graph)
                    option["nodes"][i]["parameters"].update(detail_strength=.75,detail_index=i_detail)
                    yield option
            if op=="fusion.guided_filter":
                option=deepcopy(graph)
                option["nodes"][i]["parameters"].update(guide_index=0,radius_pixels=2)
                yield option
            if op=="bias.xsdba_eqm":
                for count in (10,20):
                    option = deepcopy(graph)
                    option["nodes"][i]["parameters"]["nquantiles"] = count
                    yield option


class GraphTrials:
    """The adapter binds resources. No observation arrays leave this process."""
    def __init__(self, variable, unit, count, execute, seeds, *, positive=False, resources=(),
                 api_key=None, progress=None, context=None, provider=None, continuation=None):
        self.protocol = dict(variable=variable,unit=unit,source_count=count,resources=list(resources))
        self.execute = execute
        self.result_prefix = ""
        self.local_only = False
        self.include_controls = None
        self.seeds = list(seeds)
        self.positive = positive
        self.key, self.progress, self.provider = api_key, progress, provider
        self.prior_action = (continuation or {}).get("feedback_action")
        self.context = context or {}
        self.cache = {}
        self.receipts = []
        self.catalogue = None
        self.calls = 0
        self.focus_mask = None

    def regression_mask(self, candidate, background, truth):
        from .recipe_trials import resolution_floor
        floor = resolution_floor(self.protocol["variable"],self.protocol["unit"])
        eps = max(np.finfo(x.dtype).eps if x.dtype.kind=="f" else 0
                  for x in map(np.asarray,(candidate,background)))
        eps = min(eps,np.finfo(np.float32).eps)
        ref = np.abs(background-truth)
        tolerance = np.maximum(floor,2*eps*np.abs(background)) + max(1e-9,2*eps)*ref
        return np.abs(candidate-truth) > ref+tolerance

    def recommend(self, evidence, previous):
        from . import service, recommendations
        if self.catalogue is None:
            self.catalogue = recommendations.shared_algorithm_catalogue()
        payload = dict(stage="regime_partition",phase="group_graph_search",
                       graph_protocol=self.protocol,shared_algorithm_catalogue=self.catalogue,
                       group_evidence=evidence,previous_attempts=previous,
                       input_support=self.context,nonnegative=self.positive)
        self.calls += 1
        if self.provider is not None:
            reply = self.provider(payload)
            self.receipts.extend(reply.get("api_receipts", []))
        else:
            draft = service.preview(payload)
            reply = service.send(draft,draft.digest,False,api_key=self.key,
                                 on_progress=self.progress,on_receipt=self.receipts.append)
        if not isinstance(reply, dict):
            raise ValueError("Invalid group recommendation")
        graphs = reply.get("graphs",[])
        if not isinstance(graphs,list):
            raise ValueError("Invalid group graph response")
        return graphs[:3]

    def __call__(self, entry, features, train, truth, current, budget):
        from .recommendations import validate_graph_option
        # Bound cost by the scale budget and give structural alternatives a
        # chance before spending the entire allowance on small weight changes.
        minimum = 12 if self.context.get("role")=="aligned_grids" else 8
        limit = min(16,max(minimum,budget.trial_budget))
        entry["trial_limit"] = limit
        log = entry["graph_trials"] = []
        evidence = dict(features=summarize_observable_features(features.loc[train]),
                        rows=int(train.sum()),regressions=entry["failures"],
                        best_rmse=float(min(entry["graph_rmse"].values())))
        used = set(current)
        results = {}
        proposals = []
        def attempt(raw,origin):
            if len(log)>=limit:
                return
            item = dict(origin=origin)
            try:
                graph = validate_graph_option(dict(graph=raw),self.protocol)["graph"]
                key = self.result_prefix + graph_signature(graph)
                if key in used:
                    return
                used.add(key)
                item.update(key=key,graph=graph)
                if key not in self.cache:
                    values, support = self.execute(key,graph)
                    self.cache[key] = (values,support)
                values,support = self.cache[key]
                if values.shape!=truth.shape:
                    raise ValueError("Wrong group prediction shape")
                actual = np.asarray(values[train],float)
                if not np.isfinite(actual).all() or (self.positive and (actual<0).any()):
                    raise ValueError("Invalid group output")
                rmse = float(np.sqrt(np.mean((actual-truth[train])**2)))
                if not np.isfinite(rmse):
                    raise ValueError("Non-finite group loss")
                item.update(status="SCORED",rmse=rmse,support=support)
                results[key] = values
                proposals.append(graph)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError,RuntimeError,
                    ImportError,OSError,EcoDataError) as exc:
                item.update(status="REJECTED",reason=str(exc)[:350],error=type(exc).__name__)
            log.append(item)

        if self.progress:
            self.progress(f"分组 {entry['group']} 正在独立试跑新算法图，最多 {limit} 个")
        for turn in range(2):
            if (not self.key and self.provider is None) or self.calls>=budget.trial_budget or len(log)>=limit:
                break
            # Never forward local error strings, paths, positions or held-out labels.
            feedback = [dict(steps=[n["algorithm"] for n in t.get("graph",{}).get("nodes",[])],
                             status=t["status"],error=t.get("error"),rmse=t.get("rmse")) for t in log]
            try:
                graphs = self.recommend(evidence,feedback)
            except (ValueError,KeyError,TypeError,OSError,RuntimeError,EcoDataError) as exc:
                entry["recommendation_error"] = str(exc)[:200]
                break
            for graph in graphs:
                attempt(graph,"deepseek_revision" if turn else "deepseek")
            if not graphs or any(t.get("rmse",np.inf)<evidence["best_rmse"] for t in log):
                break
        families, duplicates = {}, []
        for graph in self.seeds:
            family = tuple(n["algorithm"] for n in graph["nodes"])
            if family in families:
                duplicates.append(graph)
            else:
                families[family] = graph
        for graph in [*families.values(),*duplicates]:
            if len(log)>=max(2,limit-1) and results:
                break
            attempt(graph,"registered")
        for graph in variants(list(proposals)+self.seeds,self.positive):
            if len(log)>=limit:
                break
            attempt(graph,"mutation")
        return results



def check_window_candidates(predictions, base, mask):
    """Remove incomplete lazy alternatives on discovery, before ranking."""
    from ecodata.algorithms.group_racing import WindowPrediction
    rejected = {}
    for key,values in list(predictions.items()):
        if key==base or not isinstance(values, WindowPrediction):
            continue
        try:
            if not np.isfinite(values[mask]).all():
                raise ValueError("incomplete development prediction")
        except (ValueError,KeyError,RuntimeError,OSError,TypeError,EcoDataError) as exc:
            rejected[key] = type(exc).__name__
            del predictions[key]
    return rejected


def development_feedback(features, predictions, truth, base, sample, budget, trials, *, allow_local=True):
    """Diagnose only discovery examples. Never consume a confirmation label for a retry."""
    from ecodata.algorithms.dynamic_regime_selection import _best_candidate_on_mask
    trials.focus_mask = None
    truth = np.asarray(truth,float)
    mask = np.zeros(len(truth),dtype=bool)
    mask[sample] = True
    rejected = check_window_candidates(predictions, base, mask)
    background = predictions[base][mask]
    if not np.isfinite(background).all() or not np.isfinite(truth[mask]).all():
        raise ValueError("Invalid reference or control on development rows")
    options = [key for key in predictions if key!=base]
    best,scores = _best_candidate_on_mask(predictions,truth,mask,options or [base])
    bad = trials.regression_mask(predictions[best][mask],background,truth[mask])
    count = int(bad.sum())
    entry = dict(group="development",failures=count,inspected=len(sample),
                 graph_rmse={k:v["RMSE"] for k,v in scores.items()},compared=best)
    if getattr(trials, "local_only", False):
        # No new uniform comparator, even when errors are widespread.
        # The order of discovery rows need not match the boolean mask.
        if not allow_local:
            return dict(entry, action="keep")
        trials.focus_mask = np.zeros_like(mask)
        trials.focus_mask[mask] = bad
        return dict(entry, action="local_search", scope="verified_station_intervals")
    if trials.prior_action:
        entry["prior_action"] = trials.prior_action
    if rejected:
        entry["invalid_candidates"] = rejected
    # Recheck the failing region on fresh discovery data. A previous local
    # hint must never dictate a split unsupported by the new features.
    if options and count<.05*len(sample) and trials.prior_action!="global_search":
        return dict(entry,action="keep")
    # Concentration must contrast a supported complement; split only on observable features.
    from sklearn.tree import DecisionTreeClassifier
    panel = features.loc[mask].select_dtypes(include="number")
    panel = panel.loc[:,np.isfinite(panel.to_numpy()).all(axis=0)]
    if allow_local and panel.shape[1] and count>=2 and not bad.all() and trials.prior_action!="global_search":
        tree = DecisionTreeClassifier(max_depth=1,min_samples_leaf=budget.min_leaf_samples,random_state=0)
        tree.fit(panel.to_numpy(),bad)
        j = tree.tree_.feature[0]
        if j>=0:
            cut = float(tree.tree_.threshold[0])
            left = panel.iloc[:,j].to_numpy()<=cut
            for direction,side in (("left",left),("right",~left)):
                if side.mean()<=.5 and (side & bad).sum()>=.7*count:
                    all_left = features[panel.columns[j]].to_numpy()<=cut
                    trials.focus_mask = all_left if direction=="left" else ~all_left
                    return dict(entry,action="local_search",affected_side=direction,condition=dict(
                        feature=str(panel.columns[j]),op="<=",threshold=cut))
    extra = trials(entry, features, mask, np.where(mask, truth, np.nan), list(predictions), budget)
    if getattr(trials, "include_controls", None) is not None:
        trials.include_controls(extra)
    predictions.update(extra)
    if len(predictions)<2:
        raise ValueError("No complete alternative on the fixed development panel")
    return dict(entry,action="global_search",added=len(extra))
