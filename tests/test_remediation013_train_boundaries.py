"""Exact C13 boundary witnesses on actual independent numerical branches."""
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_remediation012_train_roles import real_hour_3d
from test_remediation010_train_calendar import actual as hour_case
from test_remediation009_train_metpy import V as T,ctx as hourly,reopen as hours_nc
from test_c12_recovered_area_fusion import assets,V,DQM

BASE=os.getenv("C013_BASE")=="1"
FALLBACK="fusion.series_missing_fallback"
DYNAMIC="bias.dynamic_regime"
ORD="station.pykrige_ordinary3d"
MONTHLY="fusion.station_grid_monthly_ratio"
PCHIP="raster_task.pchip"
CAL="baseline.temporal_calendar_knn"
BRIDGE="bridge.station_series"

def profile(k):
    c,d,q,_,_=real_hour_3d(k)
    v="temp";d[v].attrs["physical_definition"]="point air temperature at actual WGS84 ellipsoidal height and verified UTC"
    target=c.parameters["target_grid"]
    c=replace(c,sources=(EcoDataBundle(d),),target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values))
    a=("A",ORD,["source:0"],{})
    only=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(only.z,c.parameters["target_z"])
    assert np.isfinite(only[v]).all() and only.z.attrs["vertical_datum"]==d.attrs["vertical_datum"]
    iz,iy,ix=np.indices(only[v].shape)
    vals=280.+.55*iz+.51*iy+.32*ix+.18*np.sin(iz*.67+ix*.57-iy*.81+k)
    fld=dict(only[v].attrs)
    peer=xr.Dataset({v:(only[v].dims,vals,fld)},coords=only[v].coords,attrs=dict(
        crs="EPSG:4326",time_basis="UTC",source_id=f"independent real numerical profile {k}",
        source_role="model_estimate",ecodata_resource_provenance="model_estimate",vertical_datum=d.attrs["vertical_datum"]))
    peer[v].values[0,1,1]=np.nan;peer[v].values[1,2,1]=np.nan;peer[v].values[2,2,2]=np.nan
    return c,d,q,peer,a,only

def combine(c,d,q,peer,a,*,primary=1):
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),observations=q)
    return run(c,graph(a,("B",FALLBACK,["A","source:1"],dict(primary_index=primary))))

@pytest.mark.parametrize("k",[0,1])
def test_real_ordinary3d_only_supplies_missing_cells_at_exact_matched_levels(k):
    c,d,q,peer,a,only=profile(k);v=c.variable
    result=combine(c,d,q,peer,a);z=result.data.dataset
    b=backend_report(result,FALLBACK)
    assert b["filled"]==3
    mask=~np.isfinite(peer[v].values)
    np.testing.assert_array_equal(z[v].values,np.where(mask,only[v],peer[v]))
    q_new=q.copy();q_new.value+=.67
    pa=combine(c,d,q_new,peer,a).data.dataset[v]-z[v]
    peer_new=peer.copy(deep=True);peer_new[v].values[1,1,1]+=.38
    pb=combine(c,d,q,peer_new,a).data.dataset[v]-z[v]
    np.testing.assert_allclose(pa.values[mask],.67,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(pa.values[~mask],0.)
    np.testing.assert_allclose(pb.values[1,1,1],.38,atol=1e-10)
    if not BASE:
        assert b["verified_modeled_fallback_donor"]==ORD and not b["vertical_interpolation"]
        np.testing.assert_array_equal(z[b["modeled_fallback_mask"]],mask)
        assert z[v].attrs["source_role"]=="model_estimate"
        with pytest.raises(DAGError) as exc:combine(c,d,q,peer,a,primary=0)
        assert exc.value.details["kind"]=="no_new_information"
    netcdf(z,v)
    print(json.dumps(dict(phase="old" if BASE else "new",id="12-058",k=k,
          A=float(abs(pa).max()),B=float(abs(pb).max()),NC=True,matching_levels=z.z.values.tolist(),
          fills=b["filled"],true_height_scope=not BASE)))

@pytest.mark.parametrize("error,why",[("datum","vertical datum"),("time","UTC|coordinates|same actual scalar time"),
         ("unit","height|units"),("shape","axes|height|geometry"),("held","non-protected"),
         ("source","separate"),("measured","separate")])
def test_true_metre_fallback_never_invents_coordinates_or_reuses_measured_targets(error,why):
    c,d,q,peer,a,_=profile(0)
    if error=="datum":peer.z.attrs["vertical_datum"]="EGM96 orthometric height"
    if error=="time":peer=peer.assign_coords(time=peer.time+np.timedelta64(11,"m"));peer.time.attrs["time_basis"]="UTC"
    if error=="unit":peer.z.attrs["units"]="km"
    if error=="shape":peer=peer.isel(z=0)
    if error=="held":peer.attrs["split"]="holdout"
    if error=="source":peer.attrs["source_id"]=d.attrs["source_id"]
    if error=="measured":peer.attrs["source_role"]="measured"
    with pytest.raises((ValueError,SchemaError),match=why):combine(c,d,q,peer,a)

@pytest.mark.parametrize("k",[0,1])
def test_protected_current_ground_measurements_never_become_a_second_bias_job(tmp_path,k):
    f=assets(tmp_path/"originals",k,DQM)
    raw,old,site,earlier=[f[k] for k in ("A.nc","H.nc","P.nc","HP.nc")]
    c=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(site)),V,"continuous",target_lat=tuple(site.lat),target_lon=tuple(site.lon),
        model_constraints=dict(unit="mm/day",nonnegative=True),
        parameters=dict(allow_training=True,sampling="nearest",prior_resources={"historical_simulation":old,"training_reference":earlier}))
    a=("A",MONTHLY,["source:0","source:1"],{})
    o=run(c,graph(a)).data.dataset
    keep=np.isfinite(site[V])
    np.testing.assert_array_equal(o[V].values[keep],site[V].values[keep])
    assert o.attrs["calibration_signature"] and np.isfinite(o[V]).all()
    with pytest.raises((ValueError,SchemaError),match="second bias correction") as err:
        run(c,graph(a,("B",DYNAMIC,["A"],{})))
    netcdf(o,V)
    print(json.dumps(dict(phase="old" if BASE else "new",id="12-074",k=k,refusal=str(err.value),
          NC=True,preserved_measured=int(keep.sum()),old_measured_intervals=int(earlier.time.size))))

def sample_pchip(k):
    x,_,g,r,s,holes=hour_case(k)
    y,z=np.meshgrid(x.lat.values-34.,x.lon.values-109.,indexing="ij")
    j=np.arange(len(x.time))[:,None,None]
    x[T].values[:]=282.+1.7*y+1.5*z**2+.073*j+.29*np.sin(j*.31+z-y)
    x[T].values[holes]=np.nan
    return x,g,r,s,holes

@pytest.mark.parametrize("k",[0,1])
def test_real_hourly_pchip_then_calendar_can_retains_A_without_new_B_dependency(k):
    x,g,earlier,site,holes=sample_pchip(k)
    a=("A",PCHIP,["source:0"],{})
    def raster(d):
        expect=[]
        for i,t in enumerate(d.time.values):
            if i in holes:
                expect.append(xr.DataArray(np.full((len(g.lat),len(g.lon)),np.nan),dims=("lat","lon"),
                                           coords=dict(lat=g.lat,lon=g.lon,time=t)))
                continue
            actual=run(hourly(d.isel(time=i),None,g),graph(a)).data.dataset
            np.testing.assert_array_equal(actual.time.values,t)
            expect.append(actual[T])
        original_witness=next(f for f in expect if np.isfinite(f).all())
        out=xr.concat(expect,dim=d.time).to_dataset(name=T)
        out.attrs.update(d.attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        out[T].attrs.update(original_witness.attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                             spatial_semantics="grid_estimate")
        out.time.attrs.update(time_basis="UTC",timezone="UTC")
        return out
    def carry(d,e):
        params=dict(prior_resources={"training_reference":e},allow_training=True,verified_station_target=site)
        if BASE:
            # Independently replay the actual official PCHIP for each finite
            # physical hour as a deliberate baseline control.
            verified=hourly(raster(d),None,g,**params)
            edge=graph(("S",BRIDGE,["source:0"],{"series_kind":"hourly"}),
                       ("B",CAL,["S"],{}))
        else:
            verified=hourly(d,None,g,**params)
            edge=graph(a,("S",BRIDGE,["A"],{"series_kind":"hourly"}),("B",CAL,["S"],{}))
        return run(verified,edge).data.dataset
    if BASE:
        full=hourly(x,None,g,prior_resources={"training_reference":earlier},allow_training=True,verified_station_target=site)
        with pytest.raises((ValueError,SchemaError),match="UTC|clock|single|snapshot|raster|dims|shape") as ex:
            run(full,graph(a,("S",BRIDGE,["A"],{"series_kind":"hourly"}),("B",CAL,["S"],{})))
        refusal=str(ex.value)
    else:refusal=None
    ref=carry(x,earlier)
    modified=x.copy(deep=True);modified[T].values[15,1:4,1:4]+=1.61
    independent=earlier.copy(deep=True);independent[T].values+=.43
    aa=(carry(modified,earlier)[T]-ref[T]).values
    bb=(carry(x,independent)[T]-ref[T]).values
    assert abs(aa[15])>.2
    np.testing.assert_array_equal(aa[holes],0.)
    np.testing.assert_allclose(bb[holes],.43,rtol=0,atol=1e-10)
    assert np.count_nonzero(abs(bb)>1e-9)==len(holes)
    hours_nc(ref)
    print(json.dumps(dict(phase="old" if BASE else "new",id="12-064",k=k,NC=True,prior_hours=len(earlier.time),
          genuine_pchip_utc=len(x.time)-len(holes),retained_A=float(abs(aa[15])),A_new_B=0.,actual_earlier_B=float(abs(bb).max()),
          fills=len(holes),manual_witness_only=BASE,refusal=refusal)))

def test_pchip_calendar_ordinary_desktop_uses_native_gaps_and_linked_earlier_site(tmp_path):
    from test_remediation009_train_desktop import scan_graph
    from test_remediation010_train_desktop import check_result

    x,g,prior,site,holes=sample_pchip(1)
    fg=g.assign(geom=(("lat","lon"),np.zeros((len(g.lat),len(g.lon))),{"units":"1"})).assign_attrs(
        ecodata_resource_for=x.attrs["source_id"],ecodata_resource_variable=T,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")
    files={"current.nc":(x,T),"earlier-actual.nc":(prior,T),"target.nc":(fg,"geom")}
    a=("A",PCHIP,["source:0"],{})
    user=graph(a,("B",CAL,["A"],{}))
    scan,row=scan_graph(tmp_path,files,user["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid","training_reference"}
    assert [q["algorithm"] for q in row["graph"]["nodes"]]==[PCHIP,BRIDGE,CAL]
    direct=run(hourly(x,None,g,prior_resources={"training_reference":prior},allow_training=True,verified_station_target=site),
               graph(a,("S",BRIDGE,["A"],{"series_kind":"hourly"}),("B",CAL,["S"],{}))).data.dataset
    assert np.isfinite(direct[T]).all()
    check_result(scan,row,T,direct,"12-064")

@pytest.mark.parametrize("fault,reason",[("partial_frame","whole UTC frames"),("held","(?i)held|protected|train"),
              ("different_station","location|identical target|same"),("reused_grid","separate"),
              ("overlap","strictly earlier")])
def test_pchip_preserves_gaps_and_does_not_use_changed_location_or_future_measurements(fault,reason):
    x,g,prior,site,holes=sample_pchip(0)
    if fault=="partial_frame":x[T].values[holes[0],2,2]=287.
    if fault=="held":prior.attrs["split"]="holdout"
    if fault=="different_station":prior=prior.assign_coords(lon=prior.lon+.001)
    if fault=="reused_grid":prior.attrs["source_id"]=x.attrs["source_id"]
    if fault=="overlap":
        prior=prior.assign_coords(time=prior.time+np.timedelta64(400,"D"))
        prior.time.attrs.update(timezone="UTC",time_basis="UTC")
    ctx=hourly(x,None,g,prior_resources={"training_reference":prior},allow_training=True,verified_station_target=site)
    with pytest.raises((ValueError,SchemaError),match=reason):
        run(ctx,graph(("A",PCHIP,["source:0"],{}),("S",BRIDGE,["A"],{"series_kind":"hourly"}),("B",CAL,["S"],{})))
