"""Bounded independent per-centre 1-D tails, never flatten a grid into fake dates."""
import re

import numpy as np
import xarray as xr

from .spatial_quantile_prior import _KEY, _TOKEN, MEDIAN
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT


# Each scope uses the high tail of the named statistic. The min route
# does NOT compute a cold-tail event or an extreme over an entire physical area.
STATS={MEDIAN:"median","spatial.xarray_min":"min","spatial.xarray_max":"max","spatial.xarray_mean":"mean"}
CENTRES={"spatial.nearest":"nearest","spatial.regrid.bilinear":"linear"}
PRODUCERS=frozenset({*STATS,*CENTRES})


def public(graph):
    if len(graph["nodes"])!=2:
        return False
    a,b=graph["nodes"]
    return (a["algorithm"] in PRODUCERS and not a["parameters"] and len(a["parents"])==1
            and b["algorithm"]=="bias.xsdba_extreme" and b["parents"]==[a["id"]]
            and b["id"]==graph["output"])



def verified(context,ref,hist,sim):
    p=context.parameters
    stages=context.sources[0].history
    scope=p.get("resource_preparation",{}).get("prior_graph_replay",{})
    evidence=scope.get("verified_native_spatial_quantile",{})
    operations=scope.get("operations",())
    op=operations[0] if len(operations)==1 else ""
    if not stages or stages[-1].method not in ({op,"spatial.regrid.nearest"} if op=="spatial.nearest" else {op}):
        op=""
    statistic=STATS.get(op)
    if statistic:
        same_geometry=(evidence.get("sample_statistic")==statistic
            and evidence.get("reference_preprocessed_from_same_native_centres") is True
            and evidence.get("source_members_per_output")==4
            and all(f.attrs.get("spatial_statistic")=="sample_"+statistic for f in (ref,hist,sim)))
    else:
        same_geometry=(op in CENTRES and evidence.get("centre_method")==CENTRES[op]
            and evidence.get("independently_measured_at_exact_target_centres") is True
            and evidence.get("held_reference_policy")=="same_target_centre_measurements"
            and evidence.get("no_extrapolation") is True)
    if (p.get(_KEY) is not _TOKEN or not same_geometry
            or evidence.get("actual_observed_area") is not False
            or evidence.get("actual_application_and_earlier_kernels_checked") is not True
            or not all(f.dims==("time","lat","lon") and f.sizes["lat"]*f.sizes["lon"]<=16
                       and 365<=f.sizes["time"]<=4096
                       and f.attrs.get("spatial_semantics")=="grid_estimate"
                       and f.attrs.get("units")=="K" for f in (ref,hist,sim))
            or not all(f.attrs.get("areal_support_status")==UNVERIFIED_CENTRE_SUPPORT
                       for f in (hist,sim))):
        raise ValueError("ExtremeValues needs one-dimensional time series or the actual same-prefix native measured four-centre sample statistic or reviewed target-centre replay on a bounded grid; refusing detached arrays")
    xr.align(ref,hist,join="exact")
    if any(not sim[a].equals(f[a]) for a in ("lat","lon") for f in (ref,hist)):
        raise ValueError("ExtremeValues sample statistics and nearest must correspond to exactly the same actual locations")
    check_tail(p,ref,hist,sim)


def check_tail(p,ref,hist,sim):
    q=p.get("q_thresh",.95)
    match=re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s+K",str(p.get("cluster_thresh","")))
    if not match or float(match[1])<=0 or not isinstance(q,(int,float)) or not 0<q<1:
        raise ValueError("Per-centre heat tails need a physical Kelvin threshold and an explicit valid quantile")
    t=float(match[1])
    # Minimum cluster-count screening is only a feasibility check. It is not
    # a goodness-of-fit or final acceptance claim. The external estimator
    # handles its own training threshold and the current *unlabeled* tail.
    for field in (ref,hist,sim):
        for values in field.values.reshape(len(field.time),-1).T:
            cuts=np.flatnonzero(np.diff(np.r_[False,values>t,False]))
            if cuts.size<16:
                raise ValueError("Too few separated hot clusters at a real output centre for a meaningful Extreme fit")
            high=np.quantile(values[values>t],q)
            if sum(values[lo:hi].max()>high for lo,hi in cuts.reshape(-1,2))<8:
                raise ValueError("Too few separated hot extremes at a real output centre for a meaningful Extreme fit")
