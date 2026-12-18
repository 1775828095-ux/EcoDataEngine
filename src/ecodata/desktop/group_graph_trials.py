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


def station_seeds(nonnegative):
    for name in ("bias.prior_series_affine","bias.prior_series_ratio","bias.xsdba_scaling",
                 "bias.prior_series_monthly_ratio","bias.xsdba_eqm"):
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
            if op=="bias.xsdba_eqm":
                for count in (10,20):
                    option = deepcopy(graph)
                    option["nodes"][i]["parameters"]["nquantiles"] = count
                    yield option


class GraphTrials:
    """The adapter binds resources. No observation arrays leave this process."""
    def __init__(self, variable, unit, count, execute, seeds, *, positive=False, resources=(),
                 api_key=None, progress=None, context=None):
        self.protocol = dict(variable=variable,unit=unit,source_count=count,resources=list(resources))
        self.execute = execute
        self.seeds = list(seeds)
        self.positive = positive
        self.key, self.progress = api_key, progress
        self.context = context or {}
        self.cache = {}
        self.receipts = []
        self.catalogue = None
        self.calls = 0

    def recommend(self, evidence, previous):
        from . import service, recommendations
        if self.catalogue is None:
            self.catalogue = recommendations.shared_algorithm_catalogue()
        payload = dict(stage="regime_partition",phase="group_graph_search",
                       graph_protocol=self.protocol,shared_algorithm_catalogue=self.catalogue,
                       group_evidence=evidence,previous_attempts=previous,
                       input_support=self.context,nonnegative=self.positive)
        self.calls += 1
        draft = service.preview(payload)
        reply = service.send(draft,draft.digest,False,api_key=self.key,
                             on_progress=self.progress,on_receipt=self.receipts.append)
        graphs = reply.get("graphs",[])
        if not isinstance(graphs,list):
            raise ValueError("Invalid group graph response")
        return graphs[:3]

    def __call__(self, entry, features, train, truth, current, budget):
        from .recommendations import validate_graph_option
        limit = min(8,budget.trial_budget)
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
                key = graph_signature(graph)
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
            if not self.key or self.calls>=budget.trial_budget or len(log)>=limit:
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
        for graph in self.seeds:
            if len(log)>=max(2,limit-2) and results:
                break
            attempt(graph,"registered")
        for graph in variants(list(proposals)+self.seeds,self.positive):
            if len(log)>=limit:
                break
            attempt(graph,"mutation")
        return results



def development_feedback(features, predictions, truth, base, sample, budget, trials):
    """Diagnose only discovery examples. Never consume a confirmation label for a retry."""
    from .recipe_trials import resolution_floor
    from ecodata.algorithms.dynamic_regime_selection import _best_candidate_on_mask
    truth = np.asarray(truth,float)
    mask = np.zeros(len(truth),dtype=bool)
    mask[sample] = True
    options = [key for key in predictions if key!=base]
    best,scores = _best_candidate_on_mask(predictions,truth,mask,options)
    background = predictions[base][mask]
    alt = predictions[best][mask]
    tolerance = resolution_floor(trials.protocol["variable"],trials.protocol["unit"])
    errors = np.abs(alt-truth[mask])-np.abs(background-truth[mask])
    eps = max(np.finfo(np.asarray(x).dtype).eps if np.asarray(x).dtype.kind=="f" else 0 for x in (background,alt))
    bad = errors > tolerance+max(1e-9,2*min(eps,np.finfo(np.float32).eps))*np.abs(background)
    count = int(bad.sum())
    entry = dict(group="development",failures=count,inspected=len(sample),
                 graph_rmse={k:v["RMSE"] for k,v in scores.items()},compared=best)
    if count<.05*len(sample):
        return dict(entry,action="keep")
    # Concentration must contrast a supported complement; split only on observable features.
    from sklearn.tree import DecisionTreeClassifier
    panel = features.loc[mask].select_dtypes(include="number")
    panel = panel.loc[:,np.isfinite(panel.to_numpy()).all(axis=0)]
    if panel.shape[1] and count>=2 and not bad.all():
        tree = DecisionTreeClassifier(max_depth=1,min_samples_leaf=budget.min_leaf_samples,random_state=0)
        tree.fit(panel.to_numpy(),bad)
        j = tree.tree_.feature[0]
        if j>=0:
            cut = float(tree.tree_.threshold[0])
            left = panel.iloc[:,j].to_numpy()<=cut
            for side in (left,~left):
                if side.mean()<=.5 and (side & bad).sum()>=.7*count:
                    return dict(entry,action="local_search",condition=dict(
                        feature=str(panel.columns[j]),op="<=",threshold=cut))
    extra = trials(entry,features,mask,truth,list(predictions),budget)
    predictions.update(extra)
    return dict(entry,action="global_search",added=len(extra))
