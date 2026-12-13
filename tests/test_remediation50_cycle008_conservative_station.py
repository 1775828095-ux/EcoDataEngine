"""Exact native area and earlier independent raw gauge through the public station-fit entry."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

V="precip"
A="spatial.conservative"
B="fusion.station_grid_affine"
MODEL="independent-original-highlatitude-6x6"
STATION="surveyed-native-instrument-A39"
GAPS=np.array([2,8,21,33])
APP="a-original-daily-model.nc"
POINT="b-original-station.nc"
OLD="c-earlier-daily-model.nc"
PRIOR="d-earlier-independent-gauge.nc"
GEOMETRY="e-true-conservative-target.nc"
DF="f-locked-exam-original.nc"


def declare(ds,coords,steps):
    for axis,center in coords.items():
        w=steps[axis]
        key=f"{axis}_bounds"
        ds[key]=((axis,"geo_bnds"),np.column_stack([center-w/2,center+w/2]))
        ds[axis].attrs.update(bounds=key,units="degrees_north" if axis=="lat" else "degrees_east")
    return ds


def area_oracle(raw,geometry):
    # Independent explicit integration of spherical overlap, not calling
    # either production axis matrix builder or registered spatial methods.
    fw=np.deg2rad(raw.lat_bounds.values)
    fx=np.deg2rad(raw.lon_bounds.values)
    cw=np.deg2rad(geometry.lat_bounds.values)
    cx=np.deg2rad(geometry.lon_bounds.values)
    def weights(from_,to,*,sph):
        ans=[]
        for l,r in to:
            row=[]
            func=np.sin if sph else lambda z:z
            for a,b in from_:
                lo,hi=max(l,a),min(r,b)
                val=0. if hi<=lo else (func(hi)-func(lo))/(func(r)-func(l))
                row.append(val)
            ans.append(row)
        return np.array(ans)
    y=weights(fw,cw,sph=True);x=weights(fx,cx,sph=False)
    np.testing.assert_allclose(y.sum(axis=1),1.,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(x.sum(axis=1),1.,atol=1.e-12,rtol=0)
    return np.einsum("ij,tjk,mk->tim",y,raw[V].values,x)


def fixture(folder,*,alt=False,shape=0,only_A=0.,only_B=0.,fault=None,explicit_geometry=False,bypass=False,raw_A=False):
    folder.mkdir()
    n,m=(44,366) if alt else (42,365)
    live,earlier=("2025-10-01","2020-01-01") if alt else ("2024-03-01","2018-01-01")
    heights=np.arange(6)*.4+(63.6 if alt else 57.8)
    longitudes=np.arange(6)*.4+(-39.2 if alt else -113.)
    source_coords=dict(lat=heights,lon=longitudes)
    target_width=(.67 if alt else .68)+.035*shape
    cent_y=heights[2]+.17+.06*shape
    cent_x=longitudes[2]+.09+.095*shape
    gcoords=dict(lat=cent_y+np.array([-1,0,1])*target_width,lon=cent_x+np.array([-1,0,1])*target_width)
    if fault=="outside":
        gcoords["lat"]+=.55
    geometry=declare(xr.Dataset({"geometry":(("lat","lon"),np.zeros((3,3)))},
        coords=gcoords,attrs=dict(crs="EPSG:4326",ecodata_resource_role="target_grid",
                         ecodata_resource_variable=V,ecodata_resource_for=MODEL,ecodata_resource_provenance="geometry")),
        gcoords,dict(lat=target_width,lon=target_width))
    # Exactly surveyed location: offset from A's central center and closest to
    # source cell [2,2], but covered by several true source cells.
    sy,sx=heights[2]+.12,longitudes[2]+.07
    month_current=_write(folder,APP,MODEL,live,n,right=alt)
    month_older=_write(folder,OLD,MODEL,earlier,m,right=alt,role="historical_simulation",link=MODEL)
    def native(d,off):
        z=np.arange(d.sizes["time"],dtype=float)
        y,x=np.meshgrid(np.arange(6),np.arange(6),indexing="ij")
        values=8+.36*(z%13)[:,None,None]+.57*y+.38*x+.097*(y+x)**2+ \
            (.14+.132*y*x)*np.sin(.36*z[:,None,None]+.24*y-.17*x)+off
        if off==0.:
            # This source cell contributes to A's actual target support but
            # is not the raw nearest source centre at this real gauge.
            values[8,3,2]+=only_A
        app=d.drop_dims(["lat","lon"]).assign_coords(**source_coords)
        app[V]=(("time","lat","lon"),values,dict(d[V].attrs,source_role="simulation"))
        app.attrs["source_role"]="simulation"
        return declare(app,source_coords,dict(lat=.4,lon=.4))
    app,old=native(month_current,0.),native(month_older,.33)
    truth_x=(6.5+.7*(np.arange(m)%13)+.7*np.cos(np.arange(m)*.23))
    old_truth=1.3*truth_x+.9 + only_B*(.6+.04*truth_x)
    gauge=_write(folder,POINT,STATION,live,n,station=True,right=alt,role="observations",
                 link=MODEL,station_id=STATION,holes=tuple(GAPS)).assign_coords(lat=[sy],lon=[sx])
    past=_write(folder,PRIOR,STATION,earlier,m,station=True,right=alt,role="training_reference",
                station_id=STATION,link=STATION,values=old_truth[:,None,None]).assign_coords(lat=[sy],lon=[sx])
    hold=_write(folder,DF,"independent-locked",live,n,station=True,right=alt,station_id=STATION,
               factor=2.31).assign_coords(lat=[sy],lon=[sx])
    hold.attrs.update(split="holdout",ecodata_resource_role="acceptance")
    hold.to_netcdf(folder/DF)
    if fault=="old-crs":
        old.attrs["crs"]="EPSG:3857"
    if fault=="old-bounds":
        old.lat_bounds.values[2,0]-=.07
    if fault=="wrong-old-UTC":
        old.time_bounds.values[2,0]-=np.timedelta64(2,"h")
        old.time.encoding["units"]=old.time_bounds.encoding["units"]="hours since 1990-01-01"
    if fault=="no-true-bounds":
        geometry=geometry.drop_vars("lat_bounds")
        geometry.lat.attrs.pop("bounds")
    if fault=="point-as-area":
        app[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="external-geometry":
        geometry.attrs["ecodata_resource_for"]="not-this-original-model"
    if fault=="held-observations":
        past.attrs.update(split="holdout")
    if fault=="fake-gauge":
        gauge.attrs.update(source_role="model_estimate")
    for name,data in ((APP,app),(OLD,old),(POINT,gauge),(PRIOR,past),(GEOMETRY,geometry)):
        data.to_netcdf(folder/name)
    if fault=="two-real-targets":
        geometry.to_netcdf(folder/"g-also-approved-target.nc")
    scan,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":[ids[name] for name in ids if name!=DF]},{},{})
    nodes=[] if bypass else [dict(id="regrid",algorithm=A,parents=[ids[APP]],parameters={})]
    if not raw_A:
        nodes.append(dict(id="fit",algorithm=B,parents=[ids[APP] if bypass else "regrid"],parameters={}))
    options=dict(graph=dict(nodes=nodes,output=nodes[-1]["id"]))
    if (explicit_geometry or raw_A) and not bypass:
        options["resource_bindings"]=dict(target_grid=ids[GEOMETRY])
    item=field_workflow_option(options,dict(id="actual-C8-bounded-native-area-replay",field_workflow_protocol=protocol))
    return scan,item,app,old,gauge,past,geometry


def inspect_full(folder,*,expected_exact=True,**opts):
    scan,row,app,old,gauge,past,g=fixture(folder,**opts)
    lock=lambda:sha256((folder/DF).read_bytes()).hexdigest()
    digest=lock()
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    chosen=selected_result(scan,row)
    final,=chosen["original_report"]
    assert final["output_read_back"] and not final.get("formal_acceptance")
    b=final["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    hist=b["historical_replay"]
    if not opts.get("bypass"):
        assert hist["operations"]==[A]
        expect,prior=area_oracle(app,g)[:,1,1],area_oracle(old,g)[:,1,1]
        if expected_exact:
            ar=next(t for t in final["trace"] if t["operation"]==A)["outputs"]["field"]["metadata"]["report"]
            assert ar["exact_native_daily_station_conservative"] is True
            proof=hist["verified_exact_native_daily_conservative"]
            assert proof["original_gauge_not_area"] and proof["earlier_days"]==len(old.time)
    if opts.get("bypass"):
        assert hist["operations"]==[]
        expect,prior=app[V].values[:,2,2],old[V].values[:,2,2]
    assert not hist["application_labels_used_for_fitting"] and not b["reference_used"]
    assert b["training_pairs"]==len(old.time)
    with xr.open_dataset(BytesIO(chosen["files"][0][1])) as result:
        x=result[V].values[:,0,0].copy()
        mask=np.isnan(gauge[V].values[:,0,0])
        np.testing.assert_array_equal(np.where(mask)[0],GAPS)
        np.testing.assert_array_equal(x[~mask],gauge[V].values[:,0,0][~mask])
        np.testing.assert_array_equal(np.flatnonzero(result[V+"__recovered"]),GAPS)
        np.testing.assert_array_equal(result.time_bounds,gauge.time_bounds)
        assert result[V].attrs["spatial_semantics"]=="point"
        if expected_exact and not opts.get("bypass"):
            from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
            assert result[V].attrs["source_role"]==result.attrs["source_role"]=="mixed_station_observations_and_model_estimates"
            assert "ecodata_resource_role" not in result.attrs
            with pytest.raises(ValueError,match="measured provenance"):
                check_daily_station_parent(result,V)
    assert lock()==digest
    if not opts.get("bypass"):
        expected=np.polyval(np.polyfit(prior,past[V].values[:,0,0],1),expect[GAPS])
        if expected_exact:
            np.testing.assert_allclose(x[GAPS],expected,atol=2.e-9,rtol=0)
        else:
            print("C8_AREA_ORACLE "+json.dumps(dict(alternate=opts.get("alt"),
                  absolute_B_error_against_independent_exact=float(np.max(abs(x[GAPS]-expected))))))
    return x


@pytest.mark.parametrize("alt",[0,1])
def test_C8_registered_native_conservative_and_affine_with_actual_automatic_roles(tmp_path,alt):
    flags=dict(alt=bool(alt))
    normal=inspect_full(tmp_path/"auto",**flags)
    changed=inspect_full(tmp_path/"only-A-original-nonnearest-cell",only_A=3.2,**flags)
    shape=inspect_full(tmp_path/"only-A-true-area-geometry",shape=1,**flags)
    obs=inspect_full(tmp_path/"only-B-older-real-labels",only_B=1.14,**flags)
    bare=inspect_full(tmp_path/"original-native-area-without-A",bypass=True,**flags)
    bare_changed=inspect_full(tmp_path/"unregridded-original-A-change",bypass=True,only_A=3.2,**flags)
    np.testing.assert_array_equal(bare,bare_changed)
    np.testing.assert_array_equal(np.flatnonzero(abs(changed-normal)>1.e-8),[8])
    assert min(abs(changed-normal).max(),abs(obs-normal).max(),
               abs(bare-normal).max(),abs(shape-normal).max())>.07
    print("REM50C8 "+json.dumps(dict(original_id="09-055",alternate=alt,
          A_only_nonnearest_cell_effect=float(abs(changed-normal).max()),A_only_geometry=float(abs(shape-normal).max()),
          B_only_earlier_independent_observation=float(abs(obs-normal).max()),
          without_A_difference=float(abs(bare-normal).max()),bypass_A_input_change_effect_exact_zero=True,
          original_holes=GAPS.tolist(),actual_prior_pairs=366 if alt else 365,NC=True,desktop=True,independent_area_oracle=True)))


@pytest.mark.parametrize("fault,reason",[("outside","outside"),("no-true-bounds","explicit CF"),("old-bounds","bounds"),
 ("old-crs","EPSG:4326"),("wrong-old-UTC","interval"),("point-as-area","declared area"),("external-geometry","geometry"),
 ("held-observations","Missing checked earlier"),("fake-gauge","measured provenance"),("two-real-targets","Multiple approved")])
def test_C8_native_regrid_preserves_physical_and_independent_training_guards(tmp_path,fault,reason):
    scan,row,*_=fixture(tmp_path/"wrong",fault=fault)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert reason.casefold() in row["field_trials"][-1]["failure"]["reason"].casefold(),row["field_trials"][-1]


@pytest.mark.parametrize("alt",[0,1])
def test_C8_before_explicit_geometry_still_runs_but_check_registered_latitude_numerics(tmp_path,alt):
    result=inspect_full(tmp_path/"old-matrix",alt=bool(alt),explicit_geometry=True,expected_exact=False)
    assert np.isfinite(result).all()
