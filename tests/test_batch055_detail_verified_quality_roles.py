"""Independent development stations and original forecast calibrate one true Detail UTC."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR
from test_batch049_root_detail_and_range_cases import change_one
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup


def test_087_distinct_controls_live_original_detail_to_quality_fusion():
    c,d,t=detail_setup()
    r=c.parameters["reconstruction"]
    fine=r.fine.copy(deep=True).assign_attrs(source_id="independent original native K fine anchors",source_role="measured")
    fine[VAR].values[:]+=.15
    recipe=Reconstruction(fine,r.coarse,{**r.request,"target_times":t})
    peer=d.isel(time=2).copy(deep=True).assign_attrs(source_id="independent QA forecast at original UTC",source_role="forecast")
    iy,ix=np.indices((6,6))
    peer[VAR].values[:]=281.23+.51*iy+.236*ix+.06*iy*ix+.19*np.sin(.7*ix+.6*iy)
    yy,xx=np.meshgrid(np.linspace(float(d.lat[0])+.022,float(d.lat[-1])-.018,4),
                       np.linspace(float(d.lon[0])+.033,float(d.lon[-1])-.023,4),indexing="ij")
    j=np.arange(16)
    obs=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),station_id=[f"separate original development Q{v}" for v in j],
                          value=281.64+.24*j+.28*np.sin(.53*j),time=pd.Timestamp(t[2]),variable="air_temperature",
                          unit="K",qc_flag="VALID",split=np.where(j<9,"train","validation")))
    obs.attrs.update(source_id="separate actual development thermometer stations",crs="EPSG:4326",
                     source_role="measured",time_basis="UTC",temporal_semantics="instantaneous",
                     quality_validation_scope="development_only")
    q=replace(c,sources=(*c.sources,EcoDataBundle(peer)),observations=obs,
              parameters={**c.parameters,"reconstruction":recipe,"require_verified_quality_observations":True,
                          "observation_crs":"EPSG:4326","observation_time_basis":"UTC"})
    s=("selected","bridge.select_time",[A[0]],{"timestamps":[str(t[2])]})
    b=("quality","fusion.quality_aware",[s[0],"source:2"],{})
    v=run(q,graph(A,s,b))
    z=v.data.dataset
    actual=backend_report(v,b[1])
    assert actual["actual_detail_verified_quality_UTC"]==str(t[2])
    assert actual["destination_area_statistic_verified"] is False
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate" and z[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(z.time,np.asarray(t[2]))
    exact=run(q,graph(A,s)).data.dataset.isel(time=0,drop=False)
    detached_control=replace(q,sources=(EcoDataBundle(exact),EcoDataBundle(peer)))
    original=run(detached_control,graph((b[0],b[1],["source:0","source:1"],b[3]))).data.dataset
    np.testing.assert_array_equal(original[VAR],z[VAR])
    changed=d.copy(deep=True);changed[VAR].values[2,2,2]+=1.37
    za=run(replace(q,sources=(EcoDataBundle(changed),*q.sources[1:])),graph(A,s,b)).data.dataset
    raw=obs.copy(deep=True);raw.loc[3,"value"]+=.89
    zb=run(replace(q,observations=raw),graph(A,s,b)).data.dataset
    delta_a=float(abs(za[VAR]-z[VAR]).max())
    delta_b=float(abs(zb[VAR]-z[VAR]).max())
    assert delta_a>.2 and delta_b>.09
    for bad in (obs.assign(time=obs.time+pd.Timedelta(minutes=13)),obs.assign(partition="holdout")):
        with pytest.raises(ValueError):
            run(replace(q,observations=bad),graph(A,s,b))
    reuse=obs.copy(deep=True);reuse.attrs["source_id"]=r.coarse.attrs["source_id"]
    with pytest.raises(ValueError,match="independent original"):
        run(replace(q,observations=reuse),graph(A,s,b))
    netcdf(z,VAR)
    print(f"case=87 accepted exact; A-only={delta_a}, B-only={delta_b}; NC verified")
