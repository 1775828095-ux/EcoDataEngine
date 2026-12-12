"""Scalar conversion, honest IDW geometry and actual Detail point estimates."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch043_no_false_forest_or_qa_area_qp import qcontext
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import change_one
from test_batch050_joint_rf_and_detail_sample_statistics import JOINT,setup as joint
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup

def test_013_joint_rf_real_physical_conversion_not_a_renamed_unit():
    c,_,_=joint()
    a=run(c,graph(JOINT)).data.dataset
    b=("converted","units.harmonize",[JOINT[0]],{})
    q=replace(c,parameters={**c.parameters,"target_unit":"mg/m3"},model_constraints={**c.model_constraints,"output_unit":"mg/m3"})
    v=c.variable
    out=run(q,graph(JOINT,b)).data.dataset
    np.testing.assert_allclose(out[v],a[v]/1000.,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(out.time,a.time)
    assert out[v].attrs["units"]=="mg/m3"
    altered=q.observations.copy();altered.loc[altered.index[5:11],"value"]+=.81
    moved=run(replace(q,observations=altered),graph(JOINT,b)).data.dataset
    change=float(abs(moved[v]-out[v]).max())
    assert change>.0001
    bad=replace(q,parameters={**q.parameters,"target_unit":"Pa"},model_constraints={**q.model_constraints,"output_unit":"Pa"})
    with pytest.raises(ValueError):
        run(bad,graph(JOINT,b))
    netcdf(out,v)
    log(case=13,A_only_mg_m3=change,NC=True)


def test_068_legacy_idw_really_receives_geometry_not_detail_values():
    c,d,t=detail_setup()
    base=qcontext(d.isel(time=[2]),VAR)
    s=("select","bridge.select_time",[A[0]],{"timestamps":[str(t[2])]})
    b=("idw","fusion.idw",[s[0]],{})
    q=replace(c,observations=base.observations)
    z=run(q,graph(A,s,b)).data.dataset
    x=run(change_one(q,d),graph(A,s,b)).data.dataset
    obs=q.observations.copy();obs["value"]+=.47
    y=run(replace(q,observations=obs),graph(A,s,b)).data.dataset
    np.testing.assert_allclose(x[VAR],z[VAR],rtol=0,atol=1e-10)
    np.testing.assert_allclose(y[VAR]-z[VAR],.47,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(z.time,np.asarray(t[2]))
    netcdf(z,VAR)
    log(case=68,geometry_only=True,independent_B_only_K=.47,NC=True)


def test_100_detail_values_are_new_point_estimates_with_approved_geometry():
    c,d,t=detail_setup()
    la=np.array([d.lat.values[2],(d.lat.values[2]+d.lat.values[3])*.5,d.lat.values[4]])
    lo=np.array([d.lon.values[2],(d.lon.values[2]+d.lon.values[3])*.5,d.lon.values[1]])
    pts=xr.Dataset(coords=dict(lat=("point",la),lon=("point",lo)),attrs=dict(crs="EPSG:4326",
        source_id="independently surveyed true regional interior sample coordinates",source_role="target_geometry"))
    q=replace(c,sources=(*c.sources,EcoDataBundle(pts)))
    b=("sample","bridge.grid_to_points",[A[0],"source:2"],{"method":"linear"})
    a=run(c,graph(A)).data.dataset
    receipt=run(q,graph(A,b))
    y=receipt.data.dataset
    oracle=a[VAR].interp(lat=xr.DataArray(la,dims="point"),lon=xr.DataArray(lo,dims="point"))
    np.testing.assert_allclose(y[VAR],oracle,rtol=0,atol=1e-10)
    cmp=change_one(q,d)
    shifted=run(replace(cmp,sources=(*cmp.sources,EcoDataBundle(pts))),graph(A,b)).data.dataset
    delta=float(abs(shifted[VAR]-y[VAR]).max())
    assert delta>.5 and y[VAR].attrs["spatial_semantics"]=="point_estimate"
    assert backend_report(receipt,b[1])["physical_measurements"] is False
    np.testing.assert_array_equal(y.time,t)
    for bad in (pts.assign_coords(lat=pts.lat+3.),pts.assign_attrs(split="holdout"),
                pts.assign_coords(time=xr.DataArray(t[0]-np.timedelta64(30,"m"),attrs={"time_basis":"UTC"}))):
        with pytest.raises(ValueError,match="independent geometry-only"):
            run(replace(q,sources=(*c.sources,EcoDataBundle(bad))),graph(A,b))
    netcdf(y,VAR)
    log(case=100,A_only_K=delta,verified_original_UTCs=len(t),NC=True)
