"""Approved one-interval fallback/cubic uses a real interior development tile."""
from io import BytesIO
import re

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import interpn

from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

V="temperature"
Y,X=39.2+.06*np.arange(5),112.7+.06*np.arange(6)
TY,TX=Y[:-1]+.017,X[:-1]+.016
T=np.datetime64("2025-08-19T15:00:00","ns")
BOUNDS=np.array([T,T+np.timedelta64(1,"h")])
F="fusion.series_missing_fallback"
C="raster_task.spatial.xarray_cubic"


def setup(folder, *, reserve_perturb=0., raw_perturb=0., shifted=False, verified=True):
    folder.mkdir()
    y,x=np.indices((len(Y),len(X)))
    native=281.72+.52*y+.61*x+.13*np.sin(.77*x+.68*y)+.062*x*y
    p=native.copy();q=native+.35*np.sin(y*.68-x*.28)
    p[1,2]=p[3,3]=p[4,4]=np.nan
    p[2,2]+=raw_perturb;p[4,1]+=reserve_perturb;q[0,5]+=reserve_perturb
    def ds(vals,name,bounds):
        field=xr.Dataset({V:(("lat","lon"),vals,dict(units="K",physical_variable="air_temperature",
            temporal_semantics="interval_mean",spatial_semantics="point_estimate",data_kind="continuous",
            source_role="model_estimate")),"time_bounds":("edges",bounds)},
            coords=dict(lat=Y,lon=X,time=T),attrs=dict(crs="EPSG:4326",source_role="model_estimate",source_id=name))
        field.time.attrs["bounds"]="time_bounds"
        if verified:field.time.attrs.update(time_basis="UTC",timezone="UTC")
        field.time.encoding["units"]=field.time_bounds.encoding["units"]="hours since 2025-08-19"
        field.to_netcdf(folder/(name+".nc"))
    ds(p,"primary",BOUNDS)
    # A donor interval shortened while keeping the same coordinate label.
    bnd=BOUNDS.copy()
    if shifted:bnd[1]-=np.timedelta64(11,"m")
    ds(q,"independent-donor",bnd)
    target=xr.Dataset({"domain":(("lat","lon"),np.zeros((len(TY),len(TX))))},
        coords=dict(lat=TY,lon=TX),attrs=dict(crs="EPSG:4326",source_role="geometry_only"))
    target.to_netcdf(folder/"approved-target.nc")
    scan,_=Scanner().scan(folder)
    ids={row["name"]:next(f"D{i}.F{j}" for j,v in enumerate(row["fields"],1) if v["name"] in {V,"domain"})
         for i,row in enumerate(scan["rows"],1)}
    raw=[ids["primary.nc"],ids["independent-donor.nc"]]
    geom=ids["approved-target.nc"]
    protocol=make_field_workflow_protocol(scan,{"fields":[*raw,geom]},{},{})
    graph=dict(nodes=[dict(id="A",algorithm=F,parents=raw,parameters={"primary_index":0}),
                      dict(id="B",algorithm=C,parents=["A"],parameters={})],output="B")
    row=field_workflow_option(dict(graph=graph,resource_bindings={"target_grid":geom}),
                              dict(id="checked-native-cubic",field_workflow_protocol=protocol))
    return scan,row,np.where(np.isfinite(p),p,q)


def compute(scan,row,expected,full):
    (name,payload),_,report=field_workflows.execute(scan,row,full=full)
    assert report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert not report["connection"]["quality"]["accuracy_assessed"]
    assert [n["algorithm"] for n in report["public_executed_graph"]["nodes"]]==[F,C]
    a,b=[n["outputs"]["field"]["metadata"]["report"] for n in report["trace"] if n["node"].startswith("n")]
    assert a["filled"]==(3 if full else 2) and b["boundary_extended_pixels"]==0
    sy,sx=(Y,X) if full else (Y[:-1],X[:-1])
    dy,dx=(TY,TX) if full else (TY[:-1],TX[:-1])
    y,x=np.meshgrid(dy,dx,indexing="ij")
    truth=interpn((sy,sx),expected[:len(sy),:len(sx)],np.stack([y,x],axis=-1),method="cubic")
    with xr.open_dataset(BytesIO(payload)) as read:
        np.testing.assert_allclose(read[V],truth,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(read.time_bounds,BOUNDS)
        np.testing.assert_array_equal(read.lat,dy);np.testing.assert_array_equal(read.lon,dx)
        assert read.time.values==T and read[V].attrs["spatial_semantics"]=="point_estimate"
        return read.load()


def test_real_scanner_uses_contiguous_cubic_development_not_sparse_previews(tmp_path):
    scan,row,original=setup(tmp_path/"first")
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    assert row["sample_plan"]["status"]=="native_trial_only" and row["sample_plan"]["acceptance"] is None
    trial=next(t for t in row["field_trials"] if t["status"]=="PASS" and t["phase"]=="development")
    assert [b["dimensions"] for b in trial["bindings"]]==[{"lat":4,"lon":5}]*2
    dev=compute(scan,row,original,False)
    full=compute(scan,row,original,True)
    assert dev[V].size==12 and full[V].size==20
    s,r,n=setup(tmp_path/"changed-native",raw_perturb=.82)
    changed=compute(s,r,n,False)
    assert float(abs(changed[V]-dev[V]).max())>.26
    s,r,n=setup(tmp_path/"held-perimeter-only",reserve_perturb=7.)
    held=compute(s,r,n,False)
    xr.testing.assert_equal(held[V],dev[V])


@pytest.mark.parametrize("kw,match",[
    ({"shifted":True},"actual scalar time interval"),
    ({"verified":False},"verified UTC snapshot|时间坐标未解码"),
])
def test_invalid_real_clock_support_fails_closed_in_development(tmp_path,kw,match):
    scan,row,_=setup(tmp_path/"invalid",**kw)
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert re.search(match,str(row["field_trials"]))
