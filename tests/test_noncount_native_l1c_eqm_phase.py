"""Optional narrow EQM evidence, independent of the numbered L2A history."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_noncount_batch050_l1c_quantile_galileo import (
    E, V, compare_payload, fixture, official, route, step,
)


@pytest.mark.parametrize("fault,reason", [
    ("same wrong phase", "same actual UTC cadence and phase"),
    ("different cadence", "same actual UTC cadence and phase"),
    ("same late pair", "strictly before"),
    ("L2A substituted", "harmonized L1C TOA"),
    ("wrong collection", "harmonized L1C TOA"),
    ("false same observation identity", "independent earlier measured"),
    ("protected", "independent earlier measured"),
    ("missing UTC", "same instantaneous spatial and UTC support"),
    ("wrong CRS", "same approved CRS"),
    ("wrong same shape grid", "wavelength-compatible"),
])
def test_declared_native_l1c_eqm_rejects_individually_invalid_archives(fault, reason):
    c, d, old, ref = fixture()
    if fault == "same wrong phase":
        t = old.time + np.timedelta64(12,"m")
        old, ref = old.assign_coords(time=t), ref.assign_coords(time=t)
    if fault == "different cadence":
        old, ref = old.isel(time=slice(None,None,2)),ref.isel(time=slice(None,None,2))
    if fault == "same late pair":
        t = old.time + np.timedelta64(850,"D")
        old, ref = old.assign_coords(time=t), ref.assign_coords(time=t)
    if fault == "L2A substituted":
        ref = ref.assign_attrs(processing_level="L2A", physical_variable="sentinel2_blue_surface_reflectance")
    if fault == "wrong collection":
        old, ref = old.assign_attrs(radiometry_collection="COPERNICUS/S2"), ref.assign_attrs(radiometry_collection="LANDSAT/LC09")
    if fault == "false same observation identity":
        ref = ref.assign_attrs(source_id=old.attrs["source_id"])
    if fault == "protected":
        ref = ref.assign_attrs(partition="acceptance")
    if fault == "missing UTC":
        ref = ref.drop_attrs()
        ref.attrs.update({k:v for k,v in old.attrs.items() if k not in {"timezone","time_basis","source_id","source_role"}})
        ref.attrs.update(source_id="separate-earlier-paired-optical-monitor",source_role="measured")
        ref.time.attrs.clear()
    if fault == "wrong CRS":
        old = old.assign_attrs(crs="EPSG:32610")
    if fault == "wrong same shape grid":
        ref = ref.assign_coords(lon=ref.lon + .00005)
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=dict(c.parameters,historical_simulation=old,training_reference=ref)),graph(step("eqm")))


def test_l2a_eqm_prior_fit_is_not_redefined_as_l1c():
    c, later, _, _ = fixture(physical_l1c=False)
    p=run(c,graph(step("eqm")))
    out=p.data.dataset
    np.testing.assert_array_equal(out.time,later.time)
    assert np.isfinite(out[V]).all() and float(np.abs(out[V]-later[V]).max()) > .02
    assert out[V].attrs["physical_variable"]=="sentinel2_blue_surface_reflectance"
    assert not backend_report(p,step("eqm")[1]).get("verified_harmonized_l1c_toa_prior_only")


def test_official_cpu_eqm_retains_true_original_l1c_scene_and_earlier_fit():
    official()
    c, raw, older, obs=fixture()
    when=raw.time.values[4]
    actual=route(c,raw,"eqm",when)
    baseline=actual.data.dataset
    assert baseline.time.values == when and baseline.time.attrs["timezone"]=="UTC"
    assert baseline[E].shape==(4,4,128) and np.isfinite(baseline[E]).all()
    assert backend_report(actual,step("eqm")[1])["verified_harmonized_l1c_toa_prior_only"]
    a=run(c,graph(step("eqm"))).data.dataset
    for k in ("B3","B4"):
        xr.testing.assert_identical(a[k],raw[k])
    effect={}
    for k in ("B2","B3","B4"):
        variant=raw.copy(deep=True)
        variant[k].values[4,2:6,2:6]+=.063
        w=route(c,variant,"eqm",when).data.dataset
        effect[k]=float(np.abs(w[E]-baseline[E]).max())
        assert effect[k]>.01
    alt=obs.copy(deep=True)
    alt.values[:,3:6,2:6]+=.05
    prior=replace(c,parameters=dict(c.parameters,training_reference=alt))
    later=route(prior,raw,"eqm",when).data.dataset
    effect["true independent earlier measured only"]=float(np.abs(later[E]-baseline[E]).max())
    assert effect["true independent earlier measured only"]>.01
    reloaded=compare_payload(baseline,"EQM-optional-native-L1C-Galileo.nc")
    print("exact_native_L1C_EQM "+json.dumps(dict(original_UTC=str(when),earlier=len(older.time),
            effects=effect,nc_sha256=reloaded,shape=list(baseline[E].shape),official_CPU=True)))


def test_eqm_original_rgb_companion_cannot_disagree_with_true_current_date():
    official()
    c,raw,_,_=fixture()
    raw=raw.copy(deep=True)
    raw["B3"].attrs["acquisition_utc"]="2025-11-03T19:24:00Z"
    with pytest.raises(ValueError,match="different acquisition UTC"):
        route(c,raw,"eqm",raw.time.values[4])
