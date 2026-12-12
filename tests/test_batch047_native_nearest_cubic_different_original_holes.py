from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import ctx,hour,pipe,VAR

def test_native_hourly_nearest_real_donor_drives_separate_bounded_cubic_hole():
    d=hour(6).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    d.attrs.update(source_id="original independent model surface",source_role="simulation")
    for axis in ("lat","lon"):
        q=d[axis].values
        d[axis+"_bounds"]=((axis,"edges"),q[:,None]+(q[1]-q[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    h=(2,2);donors=((1,2),(2,1),(2,3),(3,2))
    d[VAR].values[:,*h]=np.nan
    for p in donors:d[VAR].values[2,*p]=np.nan
    c=replace(ctx(d),target_lat=None,target_lon=None)
    a=dict(id="a",algorithm="baseline.temporal_nearest",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="reconstruction.grid_gap_cubic",parents=["a"],
           parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})
    def run(c,*nodes):return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    y=run(c,a,b)
    source=pipe().registry.get(a["algorithm"]).run(c).data.dataset
    assert int(source[VAR+"__recovered"].sum())==4 and int(source[VAR].isnull().sum())==6
    np.testing.assert_array_equal(y[VAR].values[np.isfinite(source[VAR])],source[VAR].values[np.isfinite(source[VAR])])
    dd=d.copy(deep=True)
    for p in donors:dd[VAR].values[1,*p]+=1.33
    changed=run(replace(c,sources=(EcoDataBundle(dd),)),a,b)
    assert float((changed[VAR]-y[VAR]).values[2,*h])>.5
    for ds,contract in [(source,"Bounded cubic"),(d,"Bounded cubic")]:
        with pytest.raises(DAGError,match=contract):
            run(replace(c,sources=(EcoDataBundle(ds),)),dict(b,parents=["source:0"]))
    raw_edge=d.copy(deep=True);raw_edge[VAR].values[:,0,0]=np.nan
    with pytest.raises(DAGError,match="proven distinct temporal and spatial gaps"):
        run(replace(c,sources=(EcoDataBundle(raw_edge),)),a,b)
    f,_=artifact(y,"same-utc-native-nearest-then-cubic.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as reread:
        np.testing.assert_array_equal(reread[VAR+"__recovered"],source[VAR+"__recovered"])
        np.testing.assert_array_equal(reread.grid_gap_recovered,source[VAR].isnull())
        np.testing.assert_array_equal(reread.time,d.time)
        assert reread[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
