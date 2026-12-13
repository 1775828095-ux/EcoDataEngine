"""Ordinary uses the actual earlier-fit DQM field, never a current reference as history."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED
from .workflow_station_ports import MEASURED


def checked_prior(ctx,original,current,receipt):
    p=ctx.parameters
    hist,ref=[p.get(k) for k in ("historical_simulation","training_reference")]
    if (hist is None or ref is None or not hasattr(hist,"dims") or not hasattr(ref,"dims")
            or hist.dims!=("time","lat","lon") or ref.dims!=hist.dims
            or not _identity(hist) or _identity(hist)!=_identity(original) or not _identity(ref)
            or _identity(ref)==_identity(original)
            or ref.attrs.get("source_role") not in MEASURED
            or hist.attrs.get("source_role") not in {"simulation","forecast","historical_simulation","model_estimate"}
            or _protected(hist.attrs,ref.attrs)
            or any(str(x.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                   or str(x.attrs.get("protected","")).strip().casefold() in {"1","true","yes"} for x in (hist,ref))
            or hist.attrs.get("split")!="train" or ref.attrs.get("split")!="train"):
        raise SchemaError("DQM to Ordinary requires actual identified earlier independent measured and historical modeled grids, not detached arrays")
    if (_identity(current)==_identity(ref) or _identity(current)==_identity(hist)):
        raise SchemaError("DQM to Ordinary current measured source must be distinct from both actual earlier fitted resources")
    app=original[ctx.variable]
    if (not np.array_equal(hist.time,ref.time) or hist.time.size<150
            or pd.Timestamp(hist.time.values[-1])>=pd.Timestamp(app.time.values[0])
            or receipt.get("training_samples")!=hist.time.size
            or pd.Timestamp(receipt.get("training_end"))!=pd.Timestamp(hist.time.values[-1])
            or receipt.get("test_used_for_fitting") is not False
            or receipt.get("training_application_overlap")!=0
            or any(not np.array_equal(h[k],app[k]) for h in (hist,ref) for k in ("lat","lon"))
            or any(h.attrs.get(k)!=app.attrs.get(k) for h in (hist,ref)
              for k in ("units","physical_variable","temporal_semantics"))):
        raise SchemaError("DQM Ordinary requires strictly earlier complete actual aligned native fit history with the same physical variable and units")
