"""C13 exact operations on bounded generated physical fields and independent guards."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from test_remediation50_cycle001_spatial import VAR, actual, context, field, op, put, witness
from test_remediation50_cycle005_spatial import identity_target
from test_remediation50_cycle008_honest_points import _native_station_background,_true_grid
from test_remediation50_cycle009_spatial import assert_choice,desktop_case,native_case
from test_remediation50_cycle010_spatial import clipped_hourly
from test_remediation50_cycle011_spatial import nc,coarse_scene,_area_oracle,centre_scene,extending_case
from test_remediation50_cycle012_spatial import actual_intervals,universal_scene
from test_reconstruction_area_estimand import bounded

RATIO="fusion.station_grid_ratio";CUBIC="spatial.xarray_cubic";CONS="spatial.regrid.conservative"
MET="station.metpy_linear";OK3="station.pykrige_ordinary3d"
RNEAR="raster_task.spatial.nearest";SELECT="bridge.select_time"
MED_FILTER="spatial.median_filter";SEM="temporal.semantic_resample"
NEAR="baseline.temporal_nearest";CLIP="raster_task.nonnegative"
MED="spatial.xarray_median";LIN="baseline.temporal_linear"
EXT="bias.xsdba_extreme";BIL="spatial.regrid.bilinear"


def test_12062_actual_station_ratio_still_cannot_supply_cubic_grid(tmp_path):
    for i in (0,1):
        c,point,old,reference=_native_station_background(tmp_path/str(i),RATIO,bool(i)); v=c.variable
        a=("A",RATIO,["source:0","source:1"],{}); p=field(c,a)
        missing=~np.isfinite(point[v].values)
        assert missing.sum()==3 and np.isfinite(p[v]).all()
        np.testing.assert_array_equal(p[v].values[~missing],point[v].values[~missing])
        earlier=reference.copy(deep=True);earlier[v].values[:]*=1.13
        change=float(abs(field(replace(c,parameters={**c.parameters,"prior_resources":{
            "historical_simulation":old,"training_reference":earlier}}),a)[v]-p[v]).max())
        assert change>.2
        d=_true_grid(v,p.time,p.time_bounds,bool(i))
        ax=tuple(tuple(d[k].values[0]+np.array([.3,.77,1.4])) for k in ("lat","lon"))
        g=identity_target(ax,"independent real different cubic target")
        local=replace(c,parameters={**c.parameters,"target_grid":g})
        with pytest.raises((ValueError,ValidationError),match="rectilinear|lat|lon|axis"):
            actual(local,a,op("B",CUBIC,"A"))
        with pytest.raises((ValueError,ValidationError),match="rectilinear|lat|lon|axis"):
            actual(local,a,op("unit","units.harmonize","A",target_unit="cm/day"),op("B",CUBIC,"unit"))
        out=field(replace(local,sources=(EcoDataBundle(d),)),op("B",CUBIC))
        assert out[v].shape[-2:]==(3,3) and np.isfinite(out[v]).all()
        nc(p,v);nc(out,v)
        witness("12-062",variant=i+1,A_prior_shifts_actual_station_only=change,individual_A_B_valid=True,NETCDF=True)


def true_point_case(i, a_id):
    if a_id==MET:
        d,c=universal_scene(i)
        q=d.isel(time=1)
        o=c.observations.loc[c.observations.time==pd.Timestamp(q.time.values)].copy()
        c=replace(put(c,q),observations=o)
        return c,q,VAR
    from test_remediation001_measured_and_vertical_routing import real3d
    c,d,o,_,_=real3d(i)
    c=replace(c,parameters={**c.parameters,"target_z":[350.]})
    return c,d,c.variable


@pytest.mark.parametrize("rid,a_id",[("12-067",MET),("12-082",OK3)])
def test_true_measured_centre_A_not_area_and_independent_true_area_B(rid,a_id):
    for i in (0,1):
        c,d,v=true_point_case(i,a_id)
        a=op("A",a_id);p=field(c,a)
        assert p[v].attrs["spatial_semantics"] in {"grid_estimate","point_estimate"} and np.isfinite(p[v]).all()
        if a_id==OK3:assert p.z.item()==350. and p.z.attrs["units"]=="m"
        q=c.observations.copy(deep=True);q["value"]+=.82+i*.14
        z=field(replace(c,observations=q),a)
        np.testing.assert_allclose(z[v]-p[v],.82+i*.14,rtol=0,atol=1e-8)
        with pytest.raises(ValueError,match="cell_mean|areal support|verified.*area"):
            actual(c,a,op("B",CONS,"A"))
        # Actual independent previously modeled area on the same physical
        # quantity, finite latitude/longitude footprints, and observed UTC.
        g,axes,dest=coarse_scene(i)
        g=g.isel(time=0,drop=True).rename({VAR:v}).assign_coords(time=xr.DataArray(d.time.values,attrs={"timezone":"UTC"}))
        if a_id==OK3:g=g.assign_coords(z=p.z.isel(z=0))
        g[v].attrs["physical_variable"]=p[v].attrs["physical_variable"]
        g[v].attrs["units"]=p[v].attrs["units"]
        bc=context(g,axes,var=v,parameters={"target_grid":dest})
        result=field(bc,op("B",CONS))
        np.testing.assert_allclose(result[v],_area_oracle(g[v].values[None],g)[0],rtol=0,atol=1e-9)
        assert result[v].shape==(2,2)
        nc(p,v);nc(result,v)
        witness(rid,variant=i+1,A_true_measured_point_effect=.82+i*.14,
                 actual_spherical_B_separately_supported=True,NETCDF=True,no_point_to_area=True)


def nearest_selection(i):
    d,v,q,g=centre_scene(i,no_gaps=True);c=context(d,q,parameters={"target_grid":g});a=op("A",RNEAR)
    wanted=[str(z) for z in d.time.values[[1,4,6]]]
    return d,v,q,g,c,a,wanted


def test_12071_raster_actually_runs_each_utc_then_choose_exact_subset_not_new_math():
    for i in (0,1):
        d,v,q,g,c,a,wanted=nearest_selection(i)
        b=op("B",SELECT,"A",timestamps=wanted)
        z=field(c,a,b);ix=[np.abs(d[k].values[:,None]-axis).argmin(0) for k,axis in zip(("lat","lon"),q)]
        expected=d[v].values[[1,4,6]][:,ix[0]][:,:,ix[1]]
        np.testing.assert_array_equal(z[v],expected)
        np.testing.assert_array_equal(z.time,d.time.values[[1,4,6]])
        other=d.copy(deep=True);other[v].values[4]+=.63+i*.16
        diff=(field(put(c,other),a,b)[v]-z[v]).values
        np.testing.assert_allclose(diff[1],.63+i*.16,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(diff[[0,2]],0.)
        with pytest.raises(DAGError,match="already|new information") as none:
            actual(c,a,op("B",SELECT,"A",timestamps=list(map(str,d.time.values))))
        assert none.value.details["no_operation"]["executed"] is False
        scalar=d.isel(time=1)
        with pytest.raises(DAGError,match="already|new information") as same_single:
            actual(put(c,scalar),a,op("B",SELECT,"A",timestamps=[str(scalar.time.values)]))
        assert same_single.value.details["no_operation"]["reason_code"]=="LIVE_RASTER_NEAREST_SINGLE_UTC_ALREADY_PRESENT"
        with pytest.raises(ValueError,match="missing|cannot|Exact"):
            actual(c,a,op("B",SELECT,"A",timestamps=[str(d.time.values[0]+np.timedelta64(4,"m"))]))
        invalid=d.copy(deep=True);invalid[v].values[2]=np.nan
        with pytest.raises(ValueError,match="finite|fabricated"):actual(put(c,invalid),a,b)
        nc(z,v)
        witness("12-071",variant=i+1,actual_new_A_centre_grids_for_each_UTC=True,retained_A_change=.63+i*.16,
                selected_only=3,new_B_numeric=False,NETCDF=True)


def test_12076_actual_existing_hour_mean_filter_then_full_interval_aggregation():
    from scipy.ndimage import median_filter
    for i in (0,1):
        d,v,_,_=actual_intervals(i,daily=False)
        c=context(d,(None,None),var=v);a,b=op("A",MED_FILTER),op("B",SEM,"A",target_time_frequency="4h")
        z=field(c,a,b)
        expect=median_filter(d[v].values,size=(1,3,3),mode="reflect").reshape(-1,4,4,4).mean(1)
        np.testing.assert_allclose(z[v],expect,rtol=0,atol=1e-10)
        p=d.copy(deep=True);p[v].values[9]+=2.4+i*.6
        diff=(field(put(c,p),a,b)[v]-z[v]).values
        np.testing.assert_allclose(diff[2],.6+i*.15,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(diff[[0,1,3,4,5]],0.)
        np.testing.assert_array_equal(nc(z,v).time_bounds,d.time_bounds.values.reshape(-1,4,2)[:,[0,-1],[0,1]])
        assert float(abs(field(c,op("B",SEM,target_time_frequency="4h"))[v]-z[v]).max())>.5
        with pytest.raises(ValueError,match="complete|aligned|UTC"):actual(put(c,d.isel(time=slice(0,-1))),a,b)
        witness("12-076",variant=i+1,actual_on_sealed_baseline=True,B_new_4_hour_window_K=.6+i*.15,NETCDF=True)


def test_12081_actual_native_nearest_repair_then_physical_pm_floor():
    for i in (0,1):
        d=clipped_hourly(i);v="pm25"
        c=context(d,(tuple(d.lat.values),tuple(d.lon.values)),var=v,unit="ug m-3",more={"nonnegative":True})
        a,b=op("A",NEAR),op("B",CLIP,"A")
        z=field(c,a,b);raw=d[v].values.copy();raw[2]=raw[1]
        np.testing.assert_array_equal(z[v],np.maximum(raw,0))
        p=d.copy(deep=True);p[v].values[1,1,1]=.81+i*.17
        out=field(put(c,p),a,b)
        assert float(out[v].values[2,1,1]-z[v].values[2,1,1])==pytest.approx(.81+i*.17)
        r=nc(z,v)
        assert int(r[z[v].attrs["recovery_mask"]].sum())==16 and r[z[v].attrs["nonnegative_projection_mask"]].values[2,1,1]==1
        for dim in ("lat","lon"):np.testing.assert_array_equal(r[dim+"_bounds"],d[dim+"_bounds"])
        with pytest.raises((ValueError,ValidationError),match="nonnegative|constraint|authorized"):
            actual(replace(c,model_constraints={"unit":"ug m-3"}),a,b)
        held=d.assign(split=("time",["train","holdout",*["train"]*(len(d.time)-2)]))
        with pytest.raises(ValueError,match="unprotected|protected"):actual(put(c,held),a,b)
        with pytest.raises((ValueError,ValidationError),match="grid|series|axis|坐标"):
            actual(put(c,d.isel(lat=1,lon=1,drop=True)),a,b)
        q=(tuple(d.lat.values),tuple(d.lon.values))
        changed_bounds=bounded(identity_target(q,"valid target centres but shifted physical footprint"))
        changed_bounds.lat_bounds.values[0,0]-=.15
        with pytest.raises(ValueError,match="footprint"):
            actual(replace(c,parameters={"target_grid":changed_bounds}),a,b)
        witness("12-081",variant=i+1,physical_PM_new_B_recovered_and_projected_value=.81+i*.17,NETCDF=True)


def test_12086_true_fixed_bin_median_then_real_linear_at_absent_frame():
    for i in (0,1):
        d,q,g=coarse_scene(i);v=VAR
        c=context(d,q,parameters={"target_grid":g});a,b=op("A",MED),op("B",LIN,"A")
        z=field(c,a,b)
        expected=np.median(d[v].values.reshape(-1,2,2,2,2),axis=(2,4))
        expected[2]=.5*(expected[1]+expected[3])
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        m=d.copy(deep=True);m[v].values[1,:2,:2]+=1.04+i*.24
        x=field(put(c,m),a,b);effect=float(x[v].values[2,0,0]-z[v].values[2,0,0])
        assert effect==pytest.approx(.52+i*.12)
        assert z[v].attrs["spatial_statistic"]=="sample_median" and z[v].attrs["spatial_semantics"]=="grid_estimate"
        nc0=nc(z,v)
        assert int(nc0[z[v].attrs["recovery_mask"]].sum())==4
        for k in ("lat","lon"):np.testing.assert_array_equal(nc0[k+"_bounds"],g[k+"_bounds"])
        full=d.copy(deep=True);full[v].values[2]=full[v].values[1]
        with pytest.raises(DAGError,match="new information") as skipped:actual(put(c,full),a,b)
        assert not skipped.value.details["no_operation"]["executed"]
        bad=d.copy(deep=True);bad.time.attrs["timezone"]="CST"
        with pytest.raises(ValueError,match="UTC"):actual(put(c,bad),a,b)
        witness("12-086",variant=i+1,A_median_changes_new_linear_B_K=effect,NETCDF=True)


def extreme_case(i,*,long=False):
    from test_remediation010_train_extreme_and_fallback import genuine_grid,extreme_route
    from test_remediation002_spatial_quantile import setup
    from test_remediation010_train_desktop import prep_long
    d,h,r,g=genuine_grid(i)
    if long:d=prep_long(d)
    c=setup(d,h,r,g);n=extreme_route()
    n["nodes"][-1]["algorithm"]=BIL
    return c,d,h,r,g,n


@pytest.mark.parametrize("i",(0,1))
def test_12087_extreme_true_independent_training_then_exact_modern_bilinear(i):
    from test_batch021_history_output_directions import run
    from ecodata.algorithms.native_extreme_bilinear import bind
    from test_remediation010_train_extreme_and_fallback import VAR as v,REG
    from test_remediation002_spatial_quantile import setup
    c,d,h,r,g,n=extreme_case(i)
    z=run(c,n).data.dataset
    cp=replace(c,parameters={**c.parameters,**n["nodes"][0]["parameters"]})
    y=REG.get(EXT).run(bind(cp,c.sources[0])).data.dataset
    np.testing.assert_allclose(z[v],y[v].interp(lat=g.lat,lon=g.lon),atol=1e-10,rtol=0)
    assert float(abs(z[v]-d[v].interp(lat=g.lat,lon=g.lon)).max())>.1
    moved=d.copy(deep=True);idx=int(moved[v].values[:,1,1].argmax())
    moved[v].values[idx,1:3,1:3]+=2.13
    picked=run(setup(moved,h,r,g),n).data.dataset
    a=float(abs(picked[v]-z[v]).max());assert a>.1
    older=r.copy(deep=True);older[v].values[:,1:3,1:3]+=.44
    assert float(abs(run(setup(d,h,older,g),n).data.dataset[v]-z[v]).max())>.12
    for rr,gg,why in [(r.assign_attrs(split="holdout"),g,"split|holdout"),
                      (r,g.assign_coords(lat=g.lat-.6),"interior|domain")]:
        with pytest.raises(ValueError,match=why):run(setup(d,h,rr,gg),n)
    np.testing.assert_array_equal(nc(z,v).time_bounds,d.time_bounds)
    witness("12-087",variant=i+1,A_only_new_B_K=a,earlier_actual_days=len(h.time),NETCDF=True)


@pytest.mark.parametrize("rid",[ "12-076","12-081","12-086"])
def test_c13_ordinary_full_native_cases_twice(tmp_path,rid):
    from scipy.ndimage import median_filter
    for i in (0,1):
        if rid=="12-076":
            d,v,_,_=actual_intervals(i,daily=False,count=15*24)
            a,b=op("A",MED_FILTER),op("B",SEM,"A",target_time_frequency="4h")
            expected=median_filter(d[v].values,size=(1,3,3),mode="reflect").reshape(-1,4,4,4).mean(1)
            g=None
        elif rid=="12-081":
            q=clipped_hourly(i);v="pm25"
            d,values=extending_case(q,v,gap=True)
            values[[5,-18],1,1]=-.81-i*.14
            values[[5,-18],2,2]=-.68
            d[v]=(q[v].dims,values,dict(q[v].attrs,ecodata_model_output_minimum=0.))
            a,b=op("A",NEAR),op("B",CLIP,"A")
            expected=values.copy()
            expected[[6,-17]]=expected[[5,-18]]
            expected=np.maximum(expected,0)
            g=None
        else:
            q,_,g=coarse_scene(i);v=VAR
            d,values=extending_case(q,v,gap=True)
            d[v]=(q[v].dims,values,dict(q[v].attrs))
            a,b=op("A",MED),op("B",LIN,"A")
            expected=np.median(values.reshape(-1,2,2,2,2),axis=(2,4))
            expected[[6,-17]]=0.5*(expected[[5,-18]]+expected[[7,-16]])
        scan,choice,ids=desktop_case(tmp_path/str(i),d,v,(a,b),geometry=g is not None,
              resource=("target_grid",g) if g is not None else None)
        if g is not None:assert choice["resource_bindings"]=={"target_grid":ids["target_grid.nc"]}
        z,report=assert_choice(scan,choice,[a[1],b[1]])
        assert report["formal_acceptance"]["score"]["status"]=="not_scored"
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        if rid=="12-076":
            np.testing.assert_array_equal(z.time_bounds,d.time_bounds.values.reshape(-1,4,2)[:,[0,-1],[0,1]])
        else:
            np.testing.assert_array_equal(z.time,d.time)
        witness(rid,variant=i+1,DESKTOP_GIVEN_GRAPH=True,NETCDF=True,native_source_UTC_hours=len(d.time),formal_scored=False)


def test_c13_ordinary_extreme_modern_bilinear_auto_binds_only_separate_earlier_roles(tmp_path):
    from copy import deepcopy
    from test_batch021_history_output_directions import run
    from test_remediation009_train_desktop import scan_graph
    from test_remediation010_train_desktop import check_result
    from test_remediation010_train_extreme_and_fallback import VAR as v
    for i in (0,1):
        root=tmp_path/str(i);root.mkdir()
        c,d,h,r,g,n=extreme_case(i,long=True)
        f=g.assign(geometry=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),{"units":"1"})).assign_attrs(
            ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v,
            ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry")
        files={"current.nc":(d,v),"earlier-actual.nc":(r,v),"earlier-model.nc":(h,v),"target.nc":(f,"geometry")}
        scan,row=scan_graph(root,files,deepcopy(n["nodes"]),unit="K")
        assert set(row["resource_bindings"])=={"target_grid","historical_simulation","training_reference"}
        expect=run(c,n).data.dataset
        check_result(scan,row,v,expect,"12-087",minimum=365)
        witness("12-087",variant=i+1,DESKTOP_GIVEN_GRAPH=True,NETCDF=True,earlier_independent_roles=True,formal_scored=False)
