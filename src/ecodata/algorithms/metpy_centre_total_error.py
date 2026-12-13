"""Use only independent earlier total errors of the exact MetPy centre recipe."""
from hashlib import sha256
from importlib.metadata import version
import json

import numpy as np

from ecodata.core.exceptions import SchemaError
from .gp_observation_interpolation_parent import RECEIPT
from .metpy_original_cohort import NATURAL
from .native_nearest_edk import _identity,_protected
from .raster_ordinary_total_error import RECIPE, _calibrate, surface


MARKER="verified_live_metpy_centre_uncertainty_recipe"


def attest(context,source,target,output,report):
    actual=output.get(context.variable)
    original=source.get(context.variable)
    proof=report.get(RECEIPT) or {}
    if (context.sources[0].history or not _identity(source) or not _identity(target)
            or _identity(source)==_identity(target) or _protected(target.attrs,*(v.attrs for v in target.coords.values()))
            or target.data_vars or not proof.get("station_keys") or not proof.get("source_fingerprint")
            or report.get("dropped_records")!=0 or report.get("outside_station_hull_fraction")!=0
            or report.get("nan_fraction")!=0 or context.auxiliaries or context.validation_reference is not None
            or original is None or not 4<=actual.size<=4096
            or any(not np.array_equal(actual[axis],target[axis]) for axis in ("lat","lon"))):
        return {}
    # The record is appended by the actual numerical plugin after this check,
    # including values used only from the actual measured cohort.
    tmp=output.assign_attrs(**{**source.attrs,**output.attrs}).copy(deep=False)
    tmp[context.variable]=actual.assign_attrs({**original.attrs,**actual.attrs})
    field=tmp[context.variable]
    if (not surface(tmp,field) or not surface(source,original)
            or field.attrs.get("spatial_semantics")!="point_estimate" or field.attrs.get("source_role")!="model_estimate"
            or field.time.values!=original.time.values or report.get("verified_observation_epoch")!=str(field.time.values)):
        return {}
    config=dict(recipe="metpy-wgs84-bounded-natural-neighbour-v1",
                metpy=version("metpy"),scipy=version("scipy"),proj=version("pyproj"),
                support={axis:field[axis].values.tolist() for axis in ("lat","lon")},
                quantity={k:field.attrs[k] for k in ("units","physical_variable","physical_definition",
                                                     "spatial_semantics","temporal_semantics")},
                fitter_network=proof["source_fingerprint"],fitter_locations=proof["station_keys"])
    sig=sha256(json.dumps(config,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return {MARKER:True,RECIPE:sig,"source_sensor_uncertainty_not_output_error":True}


def lineage(source,variable):
    ds=source.dataset
    f=ds.get(variable)
    event=source.history[-1] if source.history else None
    info=event.parameters if event and event.method==NATURAL else {}
    cohort=info.get(RECEIPT) or {}
    if (info.get(MARKER) is not True or not info.get(RECIPE) or not cohort.get("station_keys")
            or not cohort.get("source_fingerprint") or not surface(ds,f)
            or ds.attrs.get("station_interpolation_origin")!=NATURAL
            or f.attrs.get("spatial_semantics")!="point_estimate" or f.attrs.get("source_role")!="model_estimate"):
        raise SchemaError("Weighted MetPy needs the actual live exact measured centre recipe; a detached archive or sensor variance does not qualify")
    return info[RECIPE],cohort


def fingerprint(source,variable):
    return lineage(source,variable)[0]


def calibrate(application,earlier,variable,archive_identity):
    """Accept only historical same-recipe outputs and disjoint original centre observations."""
    _,fitter=lineage(application,variable)
    keys=set(fitter["station_keys"])
    y,x=np.meshgrid(application.dataset.lat.values,application.dataset.lon.values,indexing="ij")
    loc={sha256(f"loc|{a:.7f}|{b:.7f}".encode()).hexdigest() for a,b in zip(y.ravel(),x.ravel())}
    if loc & keys:
        raise SchemaError("Independent MetPy calibration target sites overlap actual fitting stations")
    def independent(reference):
        labels=reference.get("station_id")
        if (labels is None or labels.dims!=("lat","lon") or labels.size!=y.size
                or not _identity(reference)
                or sha256(_identity(reference).encode()).hexdigest()==fitter["source_fingerprint"]):
            return False
        ids={str(i).strip().casefold() for i in labels.values.ravel()}
        return len(ids)==y.size and not ids & {"","unknown","nan","none"} and not (
            {sha256(("id|"+n).encode()).hexdigest() for n in ids} & keys)
    out=_calibrate(application,earlier,variable,archive_identity,proof_for=fingerprint,operation=NATURAL,
                   check_independent=independent)
    out.attrs.update(calibration_centre_position_count=int(y.size))
    return out


def verify_external(candidate,sigma,source_ids,fitter):
    from .raster_ordinary_total_error import verify_external as verify_common

    verify_common(candidate,sigma,source_ids,label="Natural Neighbor MetPy")
    ref=str(candidate.attrs.get("calibration_reference_source_id") or "").strip().casefold()
    arc=_identity(candidate)
    if (candidate.attrs.get("calibration_centre_position_count")!=sigma.size
            or any(sha256(i.encode()).hexdigest()==fitter for i in (ref,arc))):
        raise SchemaError("MetPy total output uncertainty needs earlier physical measuring sites disjoint from the Natural Neighbor fitting network")
