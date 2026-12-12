"""An alternative for a previous direction, never double-counted in a new deck."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from scipy.spatial import cKDTree
from test_batch047_root_physical_pairs import checked,ctx,log,swap,temp,VAR
from test_batch021_history_output_directions import netcdf

A=("A","reconstruction.grid_gap_nearest",["source:0"],{})
B=("B","vertical.metpy",["A"],{"vertical_coordinate":"pressure","target_levels":[875.]})

def source():
    d=temp("2026-05-20T03",4,point=True)
    p=np.array([1000.,900.,800.])
    v=d[VAR].values[:,None,:,:]+.020*(p-850.)[None,:,None,None]
    v[:,0,:,:]+=.47
    v[1,1,2,2]=np.nan
    v[2,2,3,3]=np.nan
    d[VAR]=(("time","pressure","lat","lon"),v,dict(d[VAR].attrs))
    d=d.assign_coords(pressure=xr.DataArray(p,dims="pressure",attrs=dict(standard_name="air_pressure",
         units="hPa",axis="Z",positive="down")))
    return d

def test_actual_native_pressure_nearest_then_metpy_two_distinct_outputs_use_A():
    d=source()
    c=replace(ctx(d),target_lat=None,target_lon=None,parameters={"grid_gap_recovery":True})
    av=checked(c,A)
    np.testing.assert_array_equal(av.pressure,d.pressure);np.testing.assert_array_equal(av.time,d.time)
    valid=np.isfinite(d[VAR].values)
    np.testing.assert_array_equal(av[VAR].values[valid],d[VAR].values[valid])
    np.testing.assert_array_equal(av.grid_gap_recovered,~valid)
    lat=d.lat.values;lon=d.lon.values;zone=int((lon.mean()+180)//6)+1
    xx,yy=Transformer.from_crs(4326,32600+zone,always_xy=True).transform(*np.meshgrid(lon,lat))
    xy=np.c_[xx.ravel(),yy.ravel()]
    for t,p,y,x in [(1,1,2,2),(2,2,3,3)]:
        model=d[VAR].values[t,p].ravel();ok=np.isfinite(model);miss=y*len(lon)+x
        j=cKDTree(xy[ok]).query(xy[miss])[1]
        assert av[VAR].values[t,p,y,x]==model[ok][j]
    out=checked(c,A,B)
    np.testing.assert_allclose(out[VAR].values[:,0],.75*av[VAR].values[:,1]+.25*av[VAR].values[:,2],rtol=0,atol=1e-9)
    delta=d.copy(deep=True)
    for t,p,y,x in [(1,1,2,2),(2,2,3,3)]:
        for j,k in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
            delta[VAR].values[t,p,j,k]+=1.18
    changed=(checked(swap(c,delta),A,B)[VAR]-out[VAR]).values[:,0]
    assert changed[1,2,2]==pytest.approx(.885)
    assert changed[2,3,3]==pytest.approx(.295)
    for wrong in (d.assign_attrs(split="holdout"),d.assign_attrs(timezone="CST")):
        with pytest.raises(ValueError,match="original WGS84"):
            checked(swap(c,wrong),A,B)
    edge=d.copy(deep=True);edge[VAR].values[0,0,0,0]=np.nan
    with pytest.raises(ValueError,match="real interior"):
        checked(swap(c,edge),A,B)
    netcdf(out,VAR)
    log(previous_batch=48,previous_case=21,only_A_900_delta_K=float(changed[1,2,2]),
        only_A_800_delta_K=float(changed[2,3,3]),actual_levels_hPa=[1000,900,800],netcdf=True)


@pytest.mark.parametrize("change,detail",[
    ("nonpressure","Timed two-dimensional"),
    ("physical_unit","explicit unbounded pressure"),
    ("wrong_axis","original known horizontal"),
    ("full_profile","original WGS84"),
    ("wide_hole","real interior"),
])
def test_nearest_horizontal_never_invents_coordinates_or_unbounded_support(change,detail):
    d=source();c=replace(ctx(d),target_lat=None,target_lon=None,parameters={"grid_gap_recovery":True})
    if change=="nonpressure":
        d.pressure.attrs["standard_name"]="depth"
    elif change=="physical_unit":
        d.pressure.attrs["units"]="m"
    elif change=="wrong_axis":
        c=replace(c,target_lat=tuple(d.lat.values+.01))
    elif change=="full_profile":
        d[VAR].values[1,:,2,2]=d[VAR].values[1,:,2,1]
        d[VAR].values[2,:,3,3]=d[VAR].values[2,:,3,2]
        assert np.isfinite(d[VAR]).all()
    else:
        d[VAR].values[1,1,2,3]=np.nan
    with pytest.raises(ValueError,match=detail):
        checked(swap(c,d),A,B)
