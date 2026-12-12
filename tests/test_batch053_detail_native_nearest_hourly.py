"""Live, bounded native hourly recovery keeps original donors separate from new Detail output."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch047_root_physical_pairs import log
from test_batch050_actual_detail_nearest_independent_edk import _detail, change
from test_batch051_actual_detail_retains_native_linear_provenance import area_oracle

A=("A","baseline.temporal_nearest",["source:0"],{})
B=("B","fusion.spatiotemporal_detail",["A","source:1"],dict(fine_index=0,detail_strength=.8))

def hourly():
    d,coarse,c,_=_detail("2025-02-01",12,instantaneous=True)
    hours=pd.date_range("2025-02-01",periods=12,freq="h")
    def clock(ds):
        out=ds.assign_coords(time=hours)
        out.time.attrs.update(time_basis="UTC",timezone="UTC")
        return out
    d=clock(d);peer=clock(c.sources[1].dataset);coarse=clock(coarse)
    for ds,step in ((d,.5),(peer,.5),(coarse,1.)):
        for axis,origin in (("lat",31.),("lon",110.)):
            edges=origin+step*np.arange(ds.sizes[axis]+1)
            ds[axis+"_native_bounds"]=((axis,"two"),np.c_[edges[:-1],edges[1:]])
            ds[axis].attrs.update(bounds=axis+"_native_bounds")
    fine=clock(c.parameters["reconstruction"].fine)
    rr=Reconstruction(fine,coarse,dict(variable=c.variable,target_lat=list(d.lat.values),
          target_lon=list(d.lon.values),target_times=list(map(str,hours.to_numpy()))))
    d[c.variable].values[5,2,2]=np.nan
    return replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters=dict(reconstruction=rr)),d,coarse

def test_081_actual_hourly_nearest_changes_new_detail_cell_with_original_recovery_mask_and_locked_coarse():
    c,d,coarse=hourly()
    v=c.variable
    recovered=run(c,graph(A)).data.dataset
    assert recovered[v].values[5,2,2] == d[v].values[4,2,2]
    assert int(recovered[v+"__recovered"].sum())==1
    base=run(c,graph(A,B)).data.dataset
    np.testing.assert_allclose(area_oracle(base[v]),coarse[v],rtol=0,atol=1.e-10)
    next_hour=d.copy(deep=True)
    next_hour[v].values[4,2,2]+=.42
    changed=run(change(c,next_hour),graph(A,B)).data.dataset
    diff=float((changed[v]-base[v]).values[5,2,2])
    assert diff>.20
    np.testing.assert_allclose(area_oracle(changed[v]),coarse[v],rtol=0,atol=1.e-10)
    np.testing.assert_array_equal(changed.time,d.time)
    assert base[v].attrs.get("recovery_mask") is None, "A mask must not describe new B numbers"
    k=base[v].attrs["native_temporal_recovery_provenance"]
    native=base[k]
    assert native.dims==("time","recovery_source_lat","recovery_source_lon") and int(native.sum())==1
    np.testing.assert_array_equal(native.values,recovered[v+"__recovered"].values)
    with xr.open_dataset(BytesIO(artifact(base,"nearest-live-cell-provenance.nc",v)[0][1])) as nc:
        np.testing.assert_array_equal(nc[nc[v].attrs["native_temporal_recovery_provenance"]],native)
        np.testing.assert_array_equal(nc.time,d.time)
        np.testing.assert_array_equal(nc[v],base[v])
        np.testing.assert_allclose(area_oracle(nc[v]),coarse[v],rtol=0,atol=1.e-10)
    log(case=81,verdict="N",actual_A_only_changes_B_at_original_hole_AOD=diff,
        genuine_A_donor_UTC=str(d.time.values[4]),new_B_cell_UTC=str(d.time.values[5]),
        original_recovery_footprint_separate_from_B=True,independent_fixed_true_area=True,NC=True)

@pytest.mark.parametrize("bad,reason",[("held","Locked scoring"),("clock","regular unique actual UTC"),("edge","Finite parent fields")])
def test_081_rejects_origins_without_safe_native_nearest_support(bad,reason):
    c,d,_=hourly()
    if bad=="held":
        d=d.assign_attrs(split="holdout")
    elif bad=="clock":
        t=d.time.values.copy();t[5]+=np.timedelta64(17,"m")
        d=d.assign_coords(time=t);d.time.attrs.update(time_basis="UTC")
    else:
        d[c.variable].values[0,2,2]=np.nan
    with pytest.raises(ValueError,match=reason):
        run(change(c,d),graph(A,B))
