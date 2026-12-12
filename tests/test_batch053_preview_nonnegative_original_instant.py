from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.detail_nonnegative_native_snapshot import PM
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup
from test_batch053_monthly_xclim_detail_native_area import bounded

def config():
    c,raw,t=detail_setup()
    r=c.parameters["reconstruction"]
    d=raw.isel(time=[2]).drop_vars("time_bounds",errors="ignore")
    peer=c.sources[1].dataset.isel(time=[2])
    tt=d.time.values
    arrays=[]
    for role,ds in zip(("simulation","simulation","simulation","measured"),(d,peer,r.fine,r.coarse)):
        z=ds[[VAR]].copy(deep=True)
        z.time.attrs={k:v for k,v in z.time.attrs.items() if k!="bounds"}
        z.time.encoding.pop("bounds",None)
        z.time.attrs.update(time_basis="UTC",timezone="UTC")
        z.attrs.update(source_role=role,time_basis="UTC",crs="EPSG:4326")
        z[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean",
                           physical_variable=PM,units="ug/m3",source_role=role)
        z[VAR].values[:]=4.5+.21*(z[VAR].values-281.)
        arrays.append(bounded(z))
    d,peer,fine,coarse=arrays
    fine.attrs["source_id"]="separately controlled original sparse areal PM archive"
    f=fine[VAR]
    times=np.sort(np.append(fine.time.values,tt))
    t0,iy,ix=np.indices((len(times),f.sizes["lat"],f.sizes["lon"]))
    values=4.3+.16*iy+.089*ix+.034*iy*ix+.18*np.sin(.34*t0+.44*ix+.77*iy)
    labels=xr.DataArray(times,dims="time",attrs=fine.time.attrs)
    fine=fine.drop_dims("time").assign_coords(time=labels)
    fine[VAR]=(f.dims,values,f.attrs)
    y,x=np.indices(peer[VAR].shape[1:])
    peer[VAR].values[:]=4.82+.173*y+.07*x+.15*np.sin(.21*x+.61*y)
    coarse=coarse.sel(time=tt)
    d[VAR].values[0,2,2]=-1.5;d[VAR].values[0,3,3]=-.22
    rec=Reconstruction(fine,coarse,{**r.request,"target_times":tt})
    a=("signed","raster_task.nonnegative",["source:0"],{})
    b=(A[0],A[1],[a[0],"source:1"],A[3])
    q=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters={"reconstruction":rec},
              model_constraints={"unit":"ug/m3","nonnegative":True})
    return q,d,peer,a,b,tt

def test_099_original_instant_not_new_date_and_no_peer_observation_fabrication():
    q,d,p,a,b,t=config()
    result=run(q,graph(a,b))
    out=result.data.dataset
    h=backend_report(result,a[1])
    assert h["negative_projection_count"]==2 and h["verified_original_UTC"]==str(t[0])
    np.testing.assert_array_equal(out.time,t)
    assert out[VAR].dims==("time","lat","lon")
    rec=q.parameters["reconstruction"]
    projected=np.maximum(d[VAR].values,0.)
    mix=projected*.8+p[VAR].values*.2
    np.testing.assert_allclose(out[VAR],rec.project(mix,rec.coarse_values),rtol=0,atol=1e-10)
    changed=d.copy(deep=True);changed[VAR].values[0,2,2]=.82
    new=run(replace(q,sources=(EcoDataBundle(changed),q.sources[1])),graph(a,b)).data.dataset
    delta=float(abs(new[VAR]-out[VAR]).max())
    assert delta>.39
    netcdf(out,VAR)
    log(case=99,isolated_noncounting=True,native_UTC=str(t[0]),altered_A_only_ug_m3=delta,NC=True)

@pytest.mark.parametrize("fault",["not_approved","measured","held","peer_clock","peer_wrong_unit","pretend_instant"])
def test_099_no_changing_actual_native_role_time_or_physical_values(fault):
    q,d,p,a,b,t=config()
    if fault=="not_approved":q=replace(q,model_constraints={"unit":"ug/m3"})
    elif fault in {"measured","held"}:
        d=d.assign_attrs({"source_role":"measured"} if fault=="measured" else {"split":"holdout"})
        q=replace(q,sources=(EcoDataBundle(d),q.sources[1]))
    else:
        p=p.copy(deep=True)
        if fault=="peer_clock":
            clock=p.time.copy(data=t+np.timedelta64(1,"h"));p=p.assign_coords(time=clock)
        if fault=="peer_wrong_unit":p[VAR].attrs["units"]="mg/m3"
        if fault=="pretend_instant":p["time_bounds"]=(("time","cv"),np.array([t-np.timedelta64(1,"h"),t]).T)
        q=replace(q,sources=(q.sources[0],EcoDataBundle(p)))
    with pytest.raises(ValueError):
        run(q,graph(a,b))
