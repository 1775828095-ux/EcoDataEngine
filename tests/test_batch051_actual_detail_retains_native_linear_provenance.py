from dataclasses import replace
import numpy as np, pandas as pd, pytest, xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch047_root_physical_pairs import log
from test_batch050_actual_detail_nearest_independent_edk import _detail,change
DETAIL="fusion.spatiotemporal_detail"
def area_oracle(values):
    w=np.diff(np.sin(np.deg2rad([31.,31.5,32.,32.5,33.]))).reshape(2,2)
    return np.einsum("ij,tijkm->tik",w/w.sum(1)[:,None],np.asarray(values).reshape(-1,2,2,2,2))/2
def test_039_live_original_hourly_linear_only_repairs_real_missing_cell_then_new_detail_numbers():
    d,coarse,c,_=_detail("2025-02-01",12,instantaneous=True)
    v=c.variable
    hours=pd.date_range("2025-02-01",periods=12,freq="h")
    from ecodata.algorithms.spatiotemporal_detail import Reconstruction
    def clock(ds):
        r=ds.assign_coords(time=hours)
        r.time.attrs.update(time_basis="UTC",timezone="UTC")
        return r
    d=clock(d);peer=clock(c.sources[1].dataset);coarse=clock(coarse)
    for ds,step in ((d,.5),(peer,.5),(coarse,1.)):
        for ax,origin in (("lat",31.),("lon",110.)):
            edges=origin+step*np.arange(ds.sizes[ax]+1)
            ds[ax+"_native_bounds"]=((ax,"two"),np.c_[edges[:-1],edges[1:]])
            ds[ax].attrs.update(bounds=ax+"_native_bounds")
    fine=clock(c.parameters["reconstruction"].fine)
    rr=Reconstruction(fine,coarse,dict(variable=v,target_lat=list(d.lat.values),target_lon=list(d.lon.values),target_times=list(map(str,hours.to_numpy()))))
    d[v].values[5,2,2]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters=dict(reconstruction=rr))
    a=("A","baseline.temporal_linear",["source:0"],{})
    b=("B",DETAIL,["A","source:1"],dict(fine_index=0,detail_strength=.8))
    filled=run(c,graph(a)).data.dataset
    assert int(filled[v+"__recovered"].sum())==1
    assert filled[v].values[5,2,2] == pytest.approx((d[v].values[4,2,2]+d[v].values[6,2,2])/2.,abs=1.e-13)
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(area_oracle(out[v]),coarse[v],rtol=0,atol=1.e-10)
    donor=d.copy(deep=True);donor[v].values[4,2,2]+=.37
    modified=run(change(c,donor),graph(a,b)).data.dataset
    delta=(modified[v]-out[v]).values[5,2,2]
    assert .10<delta<.13
    np.testing.assert_array_equal(out.time,d.time)
    no_protected=d.assign_attrs(split="holdout")
    with pytest.raises(ValueError,match="Locked scoring"):
        run(change(c,no_protected),graph(a,b))
    if (flag:=out[v].attrs.get("recovery_mask")) and flag not in out:
        log(case=39,verdict="unsafe",real_B_at_original_hole_AOD=float(delta),missing_actual_A_recovery_provenance=flag)
        pytest.fail("A's real imputation marker must not dangle or become B's mask")
    rec=out.get(out[v].attrs.get("native_temporal_recovery_provenance","not_present"))
    assert rec is not None and int(rec.sum())==1 and rec.dims==("time","recovery_source_lat","recovery_source_lon")
    netcdf(out,v)
    from io import BytesIO
    from ecodata.desktop.pair_processing import artifact
    (_,payload),_=artifact(out,"actual-detail-keeps-native-linear-lineage.nc",v)
    with xr.open_dataset(BytesIO(payload)) as stored:
        name=stored[v].attrs["native_temporal_recovery_provenance"]
        np.testing.assert_array_equal(stored[name],rec)
        np.testing.assert_array_equal(stored.time,out.time)
        assert "recovery_mask" not in stored[v].attrs
    log(case=39,verdict="N",actual_B_new_fine_cell_depends_on_A_hourly_recovery=float(delta),A_original_holes=int(rec.sum()),
        true_original_UTC_native_support_preserved=True,independent_coarse_constraints_true=True,NC=True)

