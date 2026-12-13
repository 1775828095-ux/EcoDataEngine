"""No monthly climate rerun after actual same station interior nearest on intact UTC clock."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch047_root_physical_pairs import log
from test_batch049_measured_calendar_month_recovery import inputs,V

A=("A","baseline.temporal_nearest",["source:0"],{})
B=("B","reconstruction.daily_month_mean",["A"],{})
def fixture(edge=False):
    d,_,c=inputs()
    d=d.isel(lat=0,lon=0,drop=False).copy(deep=True)
    if edge:
        d[V].values[0]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),),target_lat=None,target_lon=None,model_constraints=dict(unit="mm/day"))
    return c,d

def test_022_verified_complete_same_station_daily_nearest_skips_without_new_monthly_repair():
    c,d=fixture()
    a=run(c,graph(A)).data.dataset
    np.testing.assert_array_equal(a.time_bounds,d.time_bounds)
    idx=np.flatnonzero(np.isnan(d[V].values));assert len(idx)==1 and 0<idx[0]<len(d.time)-1
    np.testing.assert_array_equal(a[V].values[idx],d[V].values[idx-1])
    with pytest.raises(DAGError) as e:
        run(c,graph(A,B))
    receipt=e.value.details["no_operation"]
    assert receipt["reason_code"]=="VERIFIED_STATION_NEAREST_ALREADY_COMPLETE_FOR_MONTHLY"
    assert e.value.trace[-1]["executed"] is False and receipt["retained_original_recovery_days"]==1
    direct=run(c,graph(("B",B[1],["source:0"],{}))).data.dataset
    assert int(direct[V+"__recovered"].sum())==1
    assert float(abs(direct[V]-a[V]).max())>.1
    _,payload=artifact(a,"already-complete-original-day-nearest.nc",V)[0]
    with xr.open_dataset(BytesIO(payload)) as restored:
        np.testing.assert_array_equal(restored[V],a[V])
        np.testing.assert_array_equal(restored.time_bounds,d.time_bounds)
        np.testing.assert_array_equal(restored[V+"__recovered"],a[V+"__recovered"])
    log(case=22,verdict="O",one_interior_actual_original_nearest_recovery=True,typed_monthly_B_executed=False,
        independently_suitable_original_series_B_climate_fills_one=True,original_native_mask_and_UTC_roundtrip=True,NC=True)

@pytest.mark.parametrize("variant",["unbounded_edge","detached","stale_fit"])
def test_022_no_false_skip_from_edge_extension_detached_product_or_late_fit(variant):
    c,d=fixture(edge=variant=="unbounded_edge")
    a=run(c,graph(A)).data.dataset
    if variant=="detached":
        got=run(replace(c,sources=(EcoDataBundle(a),)),graph(("B",B[1],["source:0"],{})))
    elif variant=="stale_fit":
        bad=c.parameters["fitted_state"].assign_attrs(training_end="2025-05-01")
        with pytest.raises(ValueError,match="precede"):
            run(replace(c,parameters=dict(c.parameters,fitted_state=bad)),graph(A,B))
        return
    else:
        got=run(c,graph(A,B))
    assert got.report["connection"]["status"]=="QUALITY_ACCEPTED"
    stage=next(t for t in got.report["trace"] if t["operation"]==B[1])
    assert stage.get("executed",True) and stage.get("outputs")
