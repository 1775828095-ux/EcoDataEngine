"""WRF-only review of lagged ocean estimates. No atmospheric test labels enter this API."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation, platform_registry
from ecodata.algorithms.spatial_fusion_task import blend_fields
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.blocked_confirmation import review
from ecodata.evaluation.quality_gates import ResultQualityGate

SHARES = (.25, .5, .75, .9, .95)
AXES = ["space", "time"]
VAR = "sea_surface_temperature"
OP = "fusion.primary_weighted_mean"


def temperature(values, coords, dims):
    return xr.DataArray(values, coords=coords, dims=dims, name=VAR, attrs={
        "units": "K", "physical_variable": VAR, "spatial_semantics": "grid_estimate",
        "temporal_semantics": "instantaneous", "time_basis": "UTC"})


def _estimate(field, source_id):
    ds = field.to_dataset(name=VAR)
    ds.attrs.update(crs="EPSG:4326", source_id=source_id, source_role="model_estimate")
    return ds


def predict(primary, support, share):
    """Use the same platform kernel for the history and native cell estimates."""
    if share not in SHARES:
        raise ValueError("WRF SST coefficient outside frozen candidates")
    if not primary.coords.to_dataset().identical(support.coords.to_dataset()) or primary.dims != support.dims:
        raise ValueError("WRF SST input support differs")
    if any(a.attrs.get("units") != "K" or a.attrs.get("physical_variable") != VAR for a in (primary, support)):
        raise ValueError("WRF SST review needs identified temperatures in K")
    raw, aux = _estimate(primary, "GFS"), _estimate(support, "OISST_PERSISTENCE")
    if share == .5:
        # The dominant-source algorithm requires a strict majority. Use the public equal blend here.
        out = raw.assign({VAR: primary.copy(data=blend_fields(primary.values, support.values, .5))})
    else:
        ctx = AlgorithmContext((EcoDataBundle(raw), EcoDataBundle(aux)), VAR, "continuous",
                               parameters=dict(primary_index=int(share < .5), primary_share=max(share,1-share)))
        out = platform_registry().get(OP).run(ctx).data.dataset
    result = out[VAR].transpose(*primary.dims)
    if not result.coords.to_dataset().equals(primary.coords.to_dataset()):
        raise ValueError("WRF SST candidate changed coordinates")
    if ResultQualityGate().validate(raw,out,variable=VAR,expected_output_unit="K")["status"] == "BLOCK":
        raise ValueError("WRF SST quality check failed")
    if not np.allclose(result, primary*share + support*(1-share), rtol=0, atol=5e-5):
        raise ValueError("WRF SST result not a finite paired combination")
    return result


def _check(group, phase, cutoff):
    bg, aux, obs = group
    for a in group:
        if a.dims != ("time","site") or not a.coords.to_dataset().identical(bg.coords.to_dataset()):
            raise ValueError("historical SST station or time mismatch")
        if a.attrs.get("units") != "K" or a.attrs.get("physical_variable") != VAR:
            raise ValueError("historical SST units or variable mismatch")
        if a.attrs.get("time_basis") != "UTC" or not len(a.time) or not len(a.site):
            raise ValueError("historical SST needs UTC timing and locations")
        if (not np.issubdtype(a.time.dtype, np.datetime64) or np.isnat(a.time.values).any()
                or np.any(a.time.values >= cutoff) or not a.time.to_index().is_monotonic_increasing):
            raise ValueError("SST evidence must precede the forecast")
    if obs.attrs.get("split") != phase or obs.attrs.get("spatial_semantics") != "point":
        raise ValueError("original buoy observations and their declared split required")
    for a in (bg,aux):
        if not np.isfinite(a.values).all() or a.attrs.get("split"):
            raise ValueError("incomplete or labelled source")
    valid = np.isfinite(obs)
    if not valid.any() or any(np.array_equal(a.values[valid],obs.values[valid]) for a in (bg,aux)):
        raise ValueError("no genuine historical reference")
    if bg.site.to_index().has_duplicates or bg.time.to_index().has_duplicates:
        raise ValueError("duplicate SST records")


def _compact(metrics):
    return {k: metrics[k] for k in ("objective","RMSE","MAE","denominator","evaluation_fingerprint")}


def select(selection, confirmation, start):
    """Freeze a candidate on one set of buoys, review once at other buoys and later dates."""
    cutoff = pd.Timestamp(start)
    if cutoff.tzinfo is None:
        raise ValueError("cycle timezone missing")
    cutoff = cutoff.tz_convert("UTC").tz_localize(None).to_datetime64()
    _check(selection,"search_validation",cutoff)
    _check(confirmation,"independent_validation",cutoff)
    bg, aux, obs = selection
    future, held_aux, held_obs = confirmation
    if (_site_ids(obs.site.values) & _site_ids(held_obs.site.values)
            or obs.time.values.max() >= held_obs.time.values.min()):
        raise ValueError("overlap in selection and confirmation")
    trial = BlockedSearchValidation(obs,VAR,axes=AXES)
    held = BlockedReference(held_obs,VAR,axes=AXES)
    controls = {key: trial(field.to_dataset()) for key,field in (("GFS",bg),("OISST_PERSISTENCE",aux))}
    comparator = min(controls,key=lambda key: controls[key]["objective"])
    scores = {share: trial(predict(bg,aux,share).to_dataset()) for share in SHARES}
    share = min(scores,key=lambda weight:scores[weight]["objective"])
    final = held(predict(future,held_aux,share).to_dataset())
    checks = {}
    for name in dict.fromkeys(("GFS",comparator)):
        baseline = held((future if name == "GFS" else held_aux).to_dataset())
        checks[name] = review(scores[share],controls[name],final,baseline,quality_pass=True)
    accepted = all(gate["recommended"] for gate in checks.values())
    return dict(default="platform_fusion" if accepted else "original_GFS",
                selected_share=share, method=OP if share != .5 else "spatial_fusion_task.blend_fields",
                comparator=comparator, checks=checks, selection={str(k):_compact(v) for k,v in scores.items()},
                controls={k:_compact(v) for k,v in controls.items()}, confirmation=_compact(final),
                selection_sites=obs.site.values.tolist(),confirmation_sites=held_obs.site.values.tolist(),
                # Keep the original daily archive stable but retain sub-day UTC times.
                selection_days=np.datetime_as_string(obs.time.values, unit="auto", timezone="UTC").tolist(),
                confirmation_days=np.datetime_as_string(held_obs.time.values, unit="auto", timezone="UTC").tolist(),
                evidence="pre-cycle historical buoy match only", upstream_independence_established=False,
                downstream_observations_used=False, forecast_skill_established=False)


def _site_ids(labels):
    sites = pd.Index(labels)
    ids = {str(site).strip() for site in sites}
    if not ids or "" in ids or sites.hasnans or len(ids) != len(sites):
        raise ValueError("missing or duplicate historical SST site")
    return ids


def _locked_period(decision, phase):
    days = decision.get(phase + "_days")
    if not isinstance(days, list) or not days or not all(isinstance(t, str) for t in days):
        raise ValueError("missing historical SST times")
    times = pd.to_datetime(days, format="ISO8601", utc=True)
    if times.hasnans or not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError("invalid historical SST times")
    return times, _site_ids(decision.get(phase + "_sites", []))


def apply_locked(frozen, cycle, primary, support, valid):
    """Only use reviews from this module, loaded by the locally pinned runner."""
    decision = dict(frozen)
    stamp = pd.Timestamp(cycle)
    earlier, selected_sites = _locked_period(decision, "selection")
    later, held_sites = _locked_period(decision, "confirmation")
    if stamp.tzinfo is None or max(earlier[-1], later[-1]) >= stamp:
        raise ValueError("SST review uses future data")
    if earlier[-1] >= later[0] or selected_sites & held_sites:
        raise ValueError("overlap in selection and confirmation")
    if (decision["default"] not in ("platform_fusion","original_GFS")
            or set(decision["checks"]) != {"GFS",decision["comparator"]}
            or any(x["recommended"] != (x["status"]=="RECOMMENDED_WITHIN_OBSERVED_WINDOWS")
                   for x in decision["checks"].values())
            or all(x["recommended"] for x in decision["checks"].values()) !=
               (decision["default"] == "platform_fusion")):
        raise ValueError("SST review decision mismatch")
    valid = np.asarray(valid)
    if valid.shape != primary.shape or valid.dtype != bool or not valid.any():
        raise ValueError("WRF SST requires actual common ocean support")
    if (primary.dims != ("y","x") or support.shape != primary.shape or not np.isfinite(primary.values).all()
            or not np.array_equal(primary.values[~valid],support.values[~valid])):
        raise ValueError("unexpected change outside common WRF SST support")
    proposal = predict(primary,support,decision["selected_share"])
    accepted = decision["default"] == "platform_fusion"
    result = primary.values.copy()
    if accepted:
        result[valid] = proposal.values[valid]
    changed = result != primary.values
    if np.any(changed & ~valid) or (accepted and not changed.any()):
        raise ValueError("unverified WRF SST changes")
    decision.update(changed_cells=int(changed.sum()),supported_cells=int(valid.sum()),
                    delivered_sha256=hashlib.sha256(result.astype("<f4").tobytes()).hexdigest())
    return result, decision


def writeback(uploads, target, delivered, decision, folder):
    """Write only the reviewed SST through the native component service and return its archive."""
    from .engineering.native import extract_native_field
    from .component_service import prepare_components
    from ecodata.interface.engineering_upload import LocalUpload

    folder = Path(folder)
    product = extract_native_field(uploads,"wrf",target,"SST")
    if product.SST.attrs.get("units","").strip() != "K" or product.SST.shape != (1,*delivered.shape):
        raise ValueError("WRF SST target mismatch")
    if not np.isfinite(delivered).all() or not np.isfinite(product.SST.values).all():
        raise ValueError("incomplete WRF ocean field")
    changed = np.count_nonzero(product.SST.values[0] != delivered)
    accepted = decision["default"] == "platform_fusion"
    if (hashlib.sha256(delivered.astype("<f4").tobytes()).hexdigest() != decision["delivered_sha256"]
            or changed != decision["changed_cells"] or bool(changed) != accepted or
            not decision["checks"] or accepted != all(x["recommended"] for x in decision["checks"].values())):
        raise ValueError("delivery does not match SST review")
    product.SST.values[0] = delivered
    output = folder/"reviewed_sst.nc"
    product.to_netcdf(output,engine="scipy",format="NETCDF3_CLASSIC")
    request = dict(type="model_component",operation="update_project",input=output.name,configuration={})
    stage = folder/"writeback"
    stage.mkdir()
    result = prepare_components([*uploads,LocalUpload(output.name,output)],"wrf",stage,task=request)
    report = folder/"sst_review.json"
    report.write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with zipfile.ZipFile(result["archive"],"a",zipfile.ZIP_DEFLATED) as z:
        z.write(report,"_ecodata/sst_review.json")
    return Path(result["archive"])
