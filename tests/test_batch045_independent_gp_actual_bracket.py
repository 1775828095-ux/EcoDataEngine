"""Baseline linear takes two actual native measured-fit GP fields, no residual sigma."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch035_median_gp_quality_time import _native_gp_frames,VAR
from test_batch041_verified_raster_utc_noops import execute,node


def test_actual_both_gp_anchors_drive_new_baseline_linear_without_stale_uncertainty():
    c,d,obs=_native_gp_frames()
    for axis in ("lat","lon"):
        v=d[axis].values
        d[axis+"_bounds"]=((axis,"bnds"),v[:,None]+(v[1]-v[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    c=replace(c,sources=(EcoDataBundle(d),),parameters=dict(c.parameters,target_grid=d[["lat_bounds","lon_bounds"]]))
    dates=d.time.values;new=dates[2]+np.timedelta64(20,"m")
    a=node("A","fusion.gp_residual","source:0")
    key="raster_successor_target_timestamps"
    b=node("B","baseline.temporal_linear","A",**{key:[str(new)]})
    old=execute(c,a).data.dataset
    y=execute(c,a,b)
    expected=(2.*old[VAR].values[2]+old[VAR].values[3])/3.
    np.testing.assert_allclose(y.data.dataset[VAR].values[0],expected,atol=1.e-9)
    for i,weight in ((2,2./3.),(3,1./3.)):
        perturbed=obs.copy(deep=True);perturbed.loc[i*6,"value"]+=.8
        w=replace(c,observations=perturbed)
        after=execute(w,a).data.dataset
        result=execute(w,a,b).data.dataset
        dd=(result[VAR]-y.data.dataset[VAR]).values[0]
        assert float(abs(dd).max())>.04
        np.testing.assert_allclose(dd,weight*(after[VAR]-old[VAR]).values[i],atol=1.e-9)
    out=y.data.dataset
    assert "residual_gp_std" not in out and "uncertainty_variable" not in out[VAR].attrs
    assert any(n["outputs"]["field"]["metadata"]["report"]["conditional_gp_sigma_transferred"] is False
               for n in y.report["trace"] if n["operation"]==b["algorithm"])
    f,_=artifact(out,"native-gp-two-real-anchors.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as z:
        np.testing.assert_array_equal(z[VAR],out[VAR])
        np.testing.assert_array_equal(z.baseline_linear_left_utc_anchor,[dates[2]])
        np.testing.assert_array_equal(z.baseline_linear_right_utc_anchor,[dates[3]])
    with pytest.raises(DAGError,match="bracketed"):
        execute(c,a,dict(b,parameters={key:[str(dates[-1]+np.timedelta64(1,"h"))]}))
    with pytest.raises(DAGError,match="actual verified"):
        execute(replace(c,sources=(EcoDataBundle(old),)),dict(b,parents=["source:0"]))
