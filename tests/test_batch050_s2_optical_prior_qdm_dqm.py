"""Same calibrated blue response, not unrelated physical fields or future training."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph
from test_batch024_prior_exact_spatial import backend_report

V="B2"
P="sentinel2_blue_surface_reflectance"
CLOCK=dict(time_basis="UTC",timezone="UTC")
META=dict(units="1",physical_variable=P,physical_definition="cross-calibrated equal physical spectral response of the blue S2 band",
          spatial_semantics="grid_estimate",temporal_semantics="instantaneous",data_kind="continuous")


def context():
    y=37.8+np.arange(4)*.0002702;x=-123.33+np.arange(4)*.0003405
    yy,xx=np.indices((4,4))
    current=pd.date_range("2025-09-12T19:12",periods=8,freq="D")
    old=pd.date_range("2024-08-01T19:12",periods=48,freq="D")
    def layer(t,origin,role):
        hn=np.arange(len(t))[:,None,None]
        val=.15+.024*yy+.034*xx+.006*yy*xx+.021*np.sin(.26*hn+.43*yy)+.011*np.cos(.132*hn+.58*xx)
        d=xr.Dataset({V:(("time","lat","lon"),val,META)},coords=dict(time=t,lat=y,lon=x),
            attrs=dict(CLOCK,source_id=origin,source_role=role,crs="EPSG:4326"))
        d.time.attrs.update(CLOCK)
        return d
    model="original similarly calibrated blue-band modeled archive"
    a=layer(current,model,"model_estimate");m=layer(old,model,"historical_simulation")
    ref=layer(old,"distinct independent earlier measured response reference","measured")
    ref[V].values[:]=.88*ref[V].values+.047
    for q in (m,ref):q[V].attrs.update(source_id=q.attrs["source_id"],source_role=q.attrs["source_role"],split="train")
    c=AlgorithmContext((EcoDataBundle(a),),V,"continuous",tuple(y),tuple(x),
        parameters=dict(training_reference=ref[V],historical_simulation=m[V],calibration_source_id=model))
    return c,a,m[V],ref[V]


@pytest.mark.parametrize("short",["qdm","dqm"])
def test_true_earlier_matching_optical_model_adjustment_remains_physical_and_preserves_actual_utc(short):
    c,a,m,ref=context()
    op="bias.xsdba_"+short
    named=("actual_prior",op,["source:0"],dict(nquantiles=10,adjustment_kind="+"))
    out=run(c,graph(named))
    f=out.data.dataset
    assert backend_report(out,op)["verified_same_band_optical_prior_only"]
    assert f[V].attrs["source_role"]=="model_estimate" and not f[V].attrs.get("split")
    assert min(f[V].values.ravel())>0 and max(f[V].values.ravel())<1
    np.testing.assert_array_equal(f.time,a.time)
    assert float(abs(f[V]-a[V]).max())>.01
    for change,match in [
       (dict(historical_simulation=m.assign_coords(time=m.time+np.timedelta64(700,"D")),
             training_reference=ref.assign_coords(time=ref.time+np.timedelta64(700,"D"))),"strictly before"),
       (dict(historical_simulation=m.assign_coords(time=m.time+np.timedelta64(12,"m")),
             training_reference=ref.assign_coords(time=ref.time+np.timedelta64(12,"m"))),"same actual UTC cadence and phase"),
       (dict(training_reference=ref.assign_attrs(source_id=m.attrs["source_id"])),"independent earlier measured"),
       (dict(training_reference=ref.assign_attrs(physical_variable="sentinel2_green_surface_reflectance")),"wavelength-compatible"),
       (dict(training_reference=ref.assign_attrs(split="holdout")),"independent earlier measured")]:
        with pytest.raises(ValueError,match=match):
            run(replace(c,parameters={**c.parameters,**change}),graph(named))
