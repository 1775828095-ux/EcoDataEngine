"""True complete native Extreme output has no monthly missing day to fill."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.dag import DAGError
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch026_extreme_native_daily_history import build,bound,rate,node_e,closure
from test_batch025_extreme_preserve_roles_and_real_fallback import station

M="reconstruction.daily_month_mean"; E="bias.xsdba_extreme"
def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def log(**kwargs):
    print(json.dumps(kwargs,sort_keys=True),flush=True)

def oldest(site,sid,base=1.43):
    raw=station(base+.12*np.sin(.11*np.arange(365)),"2018-01-01","earliest-independent-native-climate-gauge-B55",
                role="measured",split="train")
    raw=rate(raw)
    assert float(raw.lat)==float(site.lat) and float(raw.lon)==float(site.lon)
    st=xr.Dataset(dict(month_mean=raw.precipitation.groupby("time.month").mean()),attrs=dict(
      calibration_source_id=sid,retained_entity_id=site.attrs["station_id"],training_end=str(raw.time.values[-1]),unit="mm/day"))
    return raw,st

def test_053_true_full_extreme_correction_has_no_new_daily_monthly_gap():
    c,app,hist,obs,_=build(has_gaps=False)
    earliest,st=oldest(app,app.attrs["source_id"],base=1.21)
    c=bound(c,hist,obs)
    c=replace(c,parameters=dict(c.parameters,fitted_state=st))
    v=c.variable
    p=node_e(["source:0"])["parameters"]
    a=("A",E,["source:0"],p); b=("B",M,["A"],{})
    result=run(c,graph(a));front=result.data.dataset
    assert np.isfinite(front[v]).all() and float(abs(front[v]-app[v]).max())>.1
    with pytest.raises(DAGError) as caught:
        run(c,graph(a,b))
    e=caught.value
    receipt=e.details["no_operation"]
    assert receipt["reason_code"]=="VERIFIED_NATIVE_EXTREME_ALREADY_COMPLETE_FOR_MONTHLY" and e.trace[-1]["executed"] is False
    out=front;verdict="O"
    # A restored file without a live origin cannot receive this checked skip.
    detached=run(change(c,front),graph(("B",M,["source:0"],{})))
    assert detached.report["connection"]["status"]=="QUALITY_ACCEPTED"
    np.testing.assert_array_equal(detached.data.dataset[v],front[v])
    future=st.assign_attrs(training_end="2027-01-01")
    with pytest.raises(ValueError,match="precede"):
        run(replace(c,parameters=dict(c.parameters,fitted_state=future)),graph(a,b))
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds);netcdf(out,v)
    # Independently supply actual modeled missing-rain input to B; it does fill
    # where a real hole exists, unlike the fully finite adjusted series.
    missing=app.copy(deep=True);missing[v].values[14]=np.nan
    dd=run(change(c,missing),graph(("B",M,["source:0"],{}))).data.dataset
    assert int(dd[v+"__recovered"].sum())==1 and np.isfinite(dd[v]).all()
    netcdf(dd,v)
    log(case=53,verdict=verdict,very_earlier_paired_extreme_samples=len(hist.time),present_actual_finite_A_records=len(app.time),
        real_independent_earliest_B_climate_days=len(earliest.time),actual_new_B_fills_after_complete_A=0,NC=True)

