"""Non-numbered preflight: independent true QP fine area and Detail coarse role."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A
from test_batch053_root_exact_detail_and_rf import _qp_inputs

def test_042_real_qp_native_area_changes_new_detail_with_separate_observed_coarse():
    _,original,t,q,g=_qp_inputs()
    coarse=original.copy(deep=True).assign_attrs(source_id="actual original native regional forecast coarse areas",source_role="model_estimate")
    coarse[VAR].attrs["source_role"]="model_estimate"
    tt,iy,ix=np.indices(coarse[VAR].shape)
    b_coarse=coarse.copy(deep=True).assign_attrs(source_id="independently measured B coarse region instrument",source_role="measured")
    b_coarse[VAR].values[:]=280.2+.19*tt+.51*iy+.18*ix+.02*ix*iy+.08*np.sin(.46*iy+.25*tt)
    b_coarse[VAR].attrs["source_role"]="measured"
    ti,la,lo=np.indices((len(t),len(g.lat),len(g.lon)))
    def modeled(label,values):
        raw=g.assign_coords(time=coarse.time)
        raw[VAR]=(("time","lat","lon"),values,dict(coarse[VAR].attrs))
        raw.attrs.update(source_id=label,source_role="model_estimate",time_basis="UTC")
        return raw
    peer=modeled("independent B native modeled fine input",280.5+.19*ti+.21*la+.102*lo+.07*np.sin(.27*la-.46*lo))
    fine=modeled("separate B original input fine anchors",279.1+.12*ti+.30*la+.22*lo+.09*np.cos(.6*lo+.4*la))
    r=Reconstruction(fine,b_coarse,dict(variable=VAR,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),target_times=t))
    q=replace(q,sources=(EcoDataBundle(coarse),EcoDataBundle(peer)),parameters={**q.parameters,"reconstruction":r,"beta":6.})
    a=("qp","downscale.qp",["source:0"],{})
    b=(A[0],A[1],[a[0],"source:1"],A[3])
    res=run(q,graph(a,b))
    ok=res.data.dataset
    qa=backend_report(res,a[1])
    bd=backend_report(res,b[1])
    assert qa["coarse_consistency_operator"]=="verified_spherical_cell_area"
    assert bd["actual_spherical_area_qp_preserved_as_modeled_input"] is True
    np.testing.assert_array_equal(ok.time,t)
    np.testing.assert_allclose(r.aggregate(ok[VAR]),r.coarse_values,atol=1e-9,rtol=0)
    o=q.observations.copy(deep=True)
    o.loc[o.index[[8,9]],"value"]+=1.5
    modified=run(replace(q,observations=o),graph(a,b)).data.dataset
    da=float(abs(modified[VAR]-ok[VAR]).max());assert da>.2
    cb=b_coarse.copy(deep=True);cb[VAR].values[2,1,2]+=.66
    changed=replace(q,parameters={**q.parameters,"reconstruction":Reconstruction(fine,cb,r.request)})
    newer=run(changed,graph(a,b)).data.dataset
    db=float(abs(newer[VAR]-ok[VAR]).max());assert db>.5
    assert ok[VAR].attrs["source_role"]=="model_estimate"
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(ok[axis+"_bounds"],g[axis+"_bounds"])
    reused=b_coarse.assign_attrs(source_id=coarse.attrs["source_id"])
    with pytest.raises(ValueError,match="distinct original"):
        run(replace(q,parameters={**q.parameters,"reconstruction":Reconstruction(fine,reused,r.request)}),graph(a,b))
    wrong=peer.assign_attrs(split="holdout")
    with pytest.raises(ValueError,match="independent measured|independent original|spherical area"):
        run(replace(q,sources=(q.sources[0],EcoDataBundle(wrong))),graph(a,b))
    netcdf(ok,VAR)
    log(case=42,preflight_only=True,QP_actual_original_area=True,downstream_A_only_K=da,
        independent_B_coarse_K=db,original_coarse_max_error_K=qa["coarse_consistency_max_abs_error"],NC=True)
