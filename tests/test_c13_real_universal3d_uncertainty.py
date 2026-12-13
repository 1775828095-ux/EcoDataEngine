from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import run,graph
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle010_fusion_pairs import height_inputs

A="station.pykrige_universal3d"
B="fusion.uncertainty_weighted"
UP=("A",A,["source:0"],{"variogram_model":"linear"})
DOWN=("B",B,["A","source:1"],{"uncertainty_variable":"uncertainty"})
ERROR=(DAGError,SchemaError,ValueError)


def measured_reference(lat,lon,h,epoch,i,archive):
    """Same physical quantity at each actual height site, with a distinct error source."""
    y,x=np.meshgrid(np.asarray(lat),np.asarray(lon),indexing="ij")
    y=y-y.min()
    x=x-x.min()
    t=(epoch-np.datetime64("2018-01-01")) / np.timedelta64(1,"D")
    shape=(1,*y.shape)
    truth=280.73+.71*y+.48*x+.0041*h+.18*np.sin(t*.79+1.3*y+.46*x)+.16*x*y
    # Two independently specified sensor cohorts, neither the UK3 fit points nor the same prior dates.
    jitter=.043*np.sin(2.1*y+x+.42*t+1.67*archive)+.028*np.cos(.80*t+.37*archive+x)
    return (truth+jitter+archive*.11+i*.17).reshape(shape)


def forecast_values(lat,lon,h,epoch,i):
    y,x=np.meshgrid(np.asarray(lat),np.asarray(lon),indexing="ij")
    y=y-y.min()
    x=x-x.min()
    t=(epoch-np.datetime64("2018-01-01")) / np.timedelta64(1,"D")
    physical=280.94+.63*y+.59*x+.0042*h+.19*x*y+.21*i
    error=(.20+.36*y+.21*x)*np.sin(.53*t+1.57*x-.60*y)+.13*np.cos(.69*t)
    return (physical+error)[None,:,:]


def case(i):
    c,raw,_,_,h=height_inputs(i);v=c.variable
    d=c.observations.attrs["vertical_datum"]
    current=raw.time.values.copy()
    model=raw.assign_attrs(source_id=f"C13 independent Universal 3D scaffold {i}",vertical_datum=d)
    native=c.parameters["target_grid"]
    grid=xr.Dataset(coords={k:(k,native[k].values.copy()) for k in ("lat","lon")},
                    attrs={"crs":"EPSG:4326","vertical_datum":d,
                           "source_id":f"independently surveyed 3D query centres {i}","source_role":"target_geometry"})
    params=dict(target_grid=grid,observation_crs="EPSG:4326",
                observation_time_basis="UTC",vertical_unit="m",target_z=[h])
    c=replace(c,sources=(EcoDataBundle(model),),parameters=params)
    a=run(c,graph(UP)).data.dataset
    f=a[v]
    assert f.dims==("z","lat","lon") and f.z.item()==h and f.z.attrs["vertical_datum"]==d
    assert f.attrs["spatial_semantics"]=="point_estimate" and np.isfinite(f).all()
    y,x=np.indices(f.shape[-2:])
    times_a=[current-np.timedelta64(k,"D") for k in [405,385,378,348,314,274]]
    times_b=[current-np.timedelta64(k,"D") for k in [219,190,164,140,112,84]]
    past_a=[];past_b=[]
    for j,(ta,tb) in enumerate(zip(times_a,times_b)):
        a_rows=c.observations.copy(deep=True)
        a_rows["time"]=pd.Timestamp(ta).isoformat()+"Z"
        a_rows["station_id"]=a_rows.station_id.astype(str).map(lambda s:f"separate earlier UK3 fit {i} {s}")
        a_rows.attrs.update(source_id=f"archived actual 3D fitting instruments A {i}",
                            time_basis="UTC",vertical_datum=d)
        theta=a_rows.latitude-a_rows.latitude.min()
        phi=a_rows.longitude-a_rows.longitude.min()
        a_rows["value"] += .31*np.cos(.84*j+.34*theta+1.45*phi) + .12*np.sin(j*.41+theta)
        earlier=model.assign_coords(time=xr.DataArray(ta,attrs=dict(time_basis="UTC")))
        earlier_g=grid if "time" not in grid.coords else grid.assign_coords(time=earlier.time)
        result=run(replace(c,sources=(EcoDataBundle(earlier),),observations=a_rows,
                                    parameters={**params,"target_grid":earlier_g}),graph(UP)).data.dataset
        assert result.z.item()==h and result.time.values==ta
        reference_a=measured_reference(f.lat,f.lon,h,ta,i,0)
        reference_b=measured_reference(f.lat,f.lon,h,tb,i,1)
        past_a.append(result[v].values-reference_a)
        past_b.append(forecast_values(f.lat,f.lon,h,tb,i)-reference_b)
    assert max(times_a)<min(times_b)<max(times_b)<current and not set(times_a)&set(times_b)
    sa=np.std(past_a,axis=0,ddof=1);sb=np.std(past_b,axis=0,ddof=1)
    assert np.isfinite(sa).all() and np.isfinite(sb).all() and min(sa.min(),sb.min())>0.035
    assert not np.allclose(sa**2,a.kriging_variance)
    support={k:f.attrs[k] for k in ("units","physical_variable","physical_definition","spatial_semantics","temporal_semantics","time_basis") if k in f.attrs}
    for k in ("physical_variable","physical_definition","spatial_semantics","temporal_semantics","time_basis"):
        if k in a.attrs and k not in support:support[k]=a.attrs[k]
    sigma={**support,"uncertainty_kind":"standard_deviation"}
    bid=f"independent native-height forecast {i}"
    peer=xr.Dataset({v:(f.dims,forecast_values(f.lat,f.lon,h,current,i),{**support,"source_role":"forecast"}),
         "uncertainty":(f.dims,sb,{**sigma,"calibration_end":str(max(times_b)),
         "calibration_reference_source_id":f"unrelated earlier same-height reference B {i}"})},
          coords=f.coords,attrs=dict(crs="EPSG:4326",source_role="forecast",source_id=bid,
                                    time_basis="UTC",vertical_datum=d))
    side=xr.Dataset({"uncertainty":(f.dims,sa,sigma)},coords=f.coords,
          attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=f"independent verified U3 residual archive {i}",
          ecodata_resource_role="output_uncertainty",ecodata_resource_for=a.attrs["source_id"],
          ecodata_resource_variable=v,uncertainty_for_algorithm=A,ecodata_resource_provenance="independent_calibration",
          calibration_reference_source_id=f"separately surveyed earlier same-height instruments A {i}",
          calibration_reference_role="measured",calibration_end=str(max(times_a)),calibration_count=6))
    assert len({a.attrs["source_id"],peer.attrs["source_id"],side.attrs["source_id"],
                side.attrs["calibration_reference_source_id"],peer.uncertainty.attrs["calibration_reference_source_id"]})==5
    c=replace(c,sources=(*c.sources,EcoDataBundle(peer)),parameters={**params,"workflow_uncertainty_candidates":(side,)})
    return c,a,peer,side,sa,sb,h


def check(c,left_or_peer=None,side=None):
    return replace(c,sources=(c.sources[0],EcoDataBundle(left_or_peer)) if left_or_peer is not None else c.sources,
        parameters=c.parameters if side is None else {**c.parameters,"workflow_uncertainty_candidates":side})


@pytest.mark.parametrize("i",[0,1])
def test_exact_existing_uk3_real_same_metre_support_and_earlier_error(i):
    c,a,peer,side,sa,sb,h=case(i);v=c.variable
    flow=graph(UP,DOWN)
    result=run(c,flow)
    va,vb=(1/sa**2),(1/sb**2)
    expected=(va*a[v].values+vb*peer[v].values)/(va+vb)
    (_,content),_=artifact(result.data.dataset,"c13-uk3-actual-calibrated-height.nc",v)
    with xr.open_dataset(BytesIO(content)) as handle:
        out=handle.load()
    assert out.z.size==1 and out.z.attrs["units"]=="m" and out.z.attrs["vertical_datum"]==a.z.attrs["vertical_datum"]
    for k in ("lat","lon","z","time"):np.testing.assert_array_equal(out[k],a[k])
    np.testing.assert_allclose(out[v],expected,atol=2e-9,rtol=0)
    np.testing.assert_allclose(out.uncertainty,(va+vb)**-.5,atol=2e-9,rtol=0)
    different_obs=c.observations.copy(deep=True)
    different_obs.loc[5:12,"value"]+=.91
    out_a=run(replace(c,observations=different_obs),flow).data.dataset
    p=peer.copy(deep=True)
    p[v].values[0,1:3,1:3]+=.64
    out_b=run(check(c,p),flow).data.dataset
    d1,d2=[float(abs(out[v]-q[v]).max()) for q in (out_a,out_b)]
    assert min(d1,d2)>.025
    b2=side.copy(deep=True)
    b2.attrs["calibration_end"]=str(a.time.values)
    for peer2,side2,prop in (
         (peer.isel(z=0), (side,), "axis|axes"),
         (peer.assign_coords(z=peer.z.assign_attrs(vertical_datum="unrelated datum")), (side,), "vertical datum"),
         (peer.assign_coords(z=peer.z+1), (side,), "coordinate|labels"),
         (peer,(b2,),"precede"),
         (peer,(side.assign_attrs(split="holdout"),),"Held-out|held"),
         (peer,(),"Missing evidenced output uncertainty|缺少明确的不确定性变量"),
    ):
        with pytest.raises(ERROR,match=prop):
            run(check(c,peer2,side2),flow)
    wrong=("B",B,["A","source:1"],{"uncertainty_variable":"kriging_variance"})
    with pytest.raises(ERROR,match="uncertainty|variance|不确定性|方差"):
        run(check(c,side=()),graph(UP,wrong))
    print(json.dumps(dict(original_id="12-063",variant=i,A_only=d1,B_only=d2,netcdf=True,exact_height_m=h,
                    actual_prior_A=scoped(side),earlier_calibration_native_shape=list(sa.shape),mode="registered",
                    numeric_route_existed_before=True)))


def scoped(side):
    return side.attrs["calibration_end"]
