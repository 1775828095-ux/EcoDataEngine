"""A genuine raster fill cannot reuse stale source standard deviations."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch033_live_linear_gp import fixture,run,T,V,UNIT

MISSING=(0,4,4)
W=dict(id="w",algorithm="fusion.uncertainty_weighted",parents=["gap","source:1"],parameters={})

def data(method, missing=True):
    c,raw,_=fixture(); raw=raw.copy(deep=True)
    if not missing:raw[V].values[MISSING]=11.35
    peer=raw.copy(deep=True).assign_attrs(source_id="independently-characterized-physical-forecast")
    peer[V].values[MISSING]=11.52
    ij=np.indices(raw[V].shape)
    first=.3+.023*(ij[1]+ij[2]);sec=.45+.019*ij[1]+.012*ij[2]
    for data,shape in ((raw,first),(peer,sec)):
        data["uncertainty"]=(data[V].dims,shape,dict(units=UNIT,uncertainty_kind="standard_deviation"))
    aa=dict(id="gap",algorithm="reconstruction.grid_gap_"+method,parents=["source:0"],parameters={"grid_gap_recovery":True})
    return replace(c,sources=(EcoDataBundle(raw),EcoDataBundle(peer)),observations=None),raw,peer,aa

@pytest.mark.parametrize("method", ["nearest","cubic","linear"])
def test_new_estimate_requires_its_own_total_sigma(method):
    c,raw,peer,a=data(method)
    fixed=run(c,a)
    assert np.isfinite(fixed[V].values[MISSING]) and np.isnan(fixed.uncertainty.values[MISSING])
    np.testing.assert_array_equal(fixed.uncertainty.values[np.isfinite(raw[V])],
                                  raw.uncertainty.values[np.isfinite(raw[V])])
    with pytest.raises(ValueError,match="Missing evidenced output uncertainty"):
        run(c,a,W)
    # A separate earlier validation estimates a different spread at the
    # repaired cell. Runtime total uncertainty is not earlier raw sigma.
    earlier=pd.Timestamp(T)-pd.Timedelta(days=13)
    side=fixed[[V]].rename({V:"uncertainty"}).copy(deep=True)
    sa=raw.uncertainty.values.copy();sa[MISSING]=.73
    side.uncertainty.values[:]=sa
    side.uncertainty.attrs.update(uncertainty_kind="standard_deviation")
    side.attrs.update(source_id="independent earlier assessment of this actual recovery",
           ecodata_resource_role="output_uncertainty",ecodata_resource_for=raw.attrs["source_id"],
           ecodata_resource_variable=V,uncertainty_for_algorithm=a["algorithm"],
           ecodata_resource_provenance="independent_calibration",calibration_end=str(earlier),
           uncertainty_method="Independent earlier complete outputs with the identical recovery scope")
    bound={**c.parameters,"workflow_uncertainty_candidates":[side],"workflow_application_start":str(T)}
    out=run(replace(c,parameters=bound),a,W)
    b=peer.uncertainty.values
    np.testing.assert_allclose(out[V],(fixed[V]/sa**2+peer[V]/b**2)/(sa**-2+b**-2),atol=2e-12,rtol=0)
    np.testing.assert_allclose(out.uncertainty,np.sqrt(1/(sa**-2+b**-2)),atol=2e-12,rtol=0)
    f,_=artifact(out,"new-gap-value-calibrated-NC.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as r:
        np.testing.assert_array_equal(out[V],r[V]);np.testing.assert_array_equal(out.uncertainty,r.uncertainty)
    for other in (side.assign_attrs(calibration_end=str(T)),side.assign_coords(time=fixed.time+np.timedelta64(5,"m"))):
        with pytest.raises(ValueError,match="Invalid output uncertainty"):
            run(replace(c,parameters={**bound,"workflow_uncertainty_candidates":[other]}),a,W)

def test_no_new_gap_no_requirement_to_invent_a_new_calibration():
    c,raw,peer,a=data("nearest",False)
    res=run(c,a,W)
    np.testing.assert_allclose(res[V],(raw[V]/raw.uncertainty**2+peer[V]/peer.uncertainty**2)/
                                (raw.uncertainty**-2+peer.uncertainty**-2),rtol=0,atol=2e-12)
