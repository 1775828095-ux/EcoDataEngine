"""Actual prior field training, existing native gap, separate requested UTC nearest."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import xarray as xr
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


@pytest.mark.parametrize("method",["nearest","ffill","linear"])
def test_actual_prior_forest_baseline_preserves_original_recovery_and_no_extrapolation(method):
    current=hour(6).drop_vars("time_bounds")
    current.time.attrs.pop("bounds")
    current[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    current.attrs.update(source_id="real-model-on-fixed-native-grid",source_role="simulation")
    for axis in ("lat","lon"):
        v=current[axis].values
        current[axis+"_bounds"]=((axis,"edges"),v[:,None]+(v[1]-v[0])*np.array([-.5,.5]))
        current[axis].attrs["bounds"]=axis+"_bounds"
    time=current.time.values
    earlier=time[0]-np.timedelta64(42,"D")+np.arange(8)*np.timedelta64(1,"h")
    all_times=np.r_[earlier,time]
    iy,ix=np.indices((6,6))
    meteo=1.+.13*iy[None]+.31*ix[None]+.08*np.arange(len(all_times))[:,None,None]
    z=278+.7*meteo+.28*np.sin(.4*meteo)
    z[8:]=np.nan
    aux=xr.Dataset({
        "predictor":(("time","lat","lon"),meteo,dict(units="1",feature_role="covariate")),
        "training_target":(("time","lat","lon"),z,dict(units="K",split="train"))},
        coords=dict(time=all_times,lat=current.lat,lon=current.lon),
        attrs=dict(source_id="real-earlier-paired-field-new-covariates",crs="EPSG:4326",training_end=str(earlier[-1])))
    current[VAR].values[2,2,2]=np.nan
    c=replace(ctx(current),auxiliaries=(aux,),parameters=dict(grid_gap_recovery=True))
    a=dict(id="A",algorithm="reconstruction.prior_grid_forest",parents=["source:0"],parameters=dict(grid_predictor_features=["predictor"]))
    q=time[2]+np.timedelta64(12,"m")
    key="raster_successor_target_timestamps"
    b=dict(id="B",algorithm=f"baseline.temporal_{method}",parents=["A"],parameters={key:[str(q)]})
    p=pipe()
    def run(c,*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                           allow_method_replanning=False).data.dataset
    y=run(c,a,b)
    first=run(c,a)
    if method=="linear":
        np.testing.assert_allclose(y[VAR].values[0],.8*first[VAR].values[2]+.2*first[VAR].values[3],atol=1.e-11)
    else:
        np.testing.assert_array_equal(y[VAR].values[0],first[VAR].values[2])
    alt=aux.copy(deep=True);alt.training_target.values[:8]+=1.56
    z=run(replace(c,auxiliaries=(alt,)),a,b)
    np.testing.assert_allclose((z[VAR]-y[VAR]).values[0,2,2],1.56*(.8 if method=="linear" else 1.))
    assert y[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    if method=="ffill":
        later=current.copy(deep=True);later[VAR].values[3,2,2]+=79.
        n=run(replace(c,sources=(EcoDataBundle(later),)),a,b)
        np.testing.assert_array_equal(n[VAR],y[VAR])
        np.testing.assert_array_equal(y.baseline_ffill_anchor_time,[time[2]])
    f,_=artifact(y,"actual-forest-earlier-utc.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as reread:
        assert reread.forest_true_original_recovered_cells.sum().item()==1
        assert reread.forest_recovered_native_anchor_contribution[0,2,2].item()
        np.testing.assert_array_equal(reread.forest_original_anchor_time,time)
        np.testing.assert_array_equal(reread[VAR],y[VAR])
        if method=="linear":
            np.testing.assert_array_equal(reread.baseline_linear_left_utc_anchor,[time[2]])
            np.testing.assert_array_equal(reread.baseline_linear_right_utc_anchor,[time[3]])
    if method=="linear":
        right=current.copy(deep=True);right[VAR].values[3,2,2]+=2.25
        rr=run(replace(c,sources=(EcoDataBundle(right),)),a,b)
        np.testing.assert_allclose((rr[VAR]-y[VAR]).values[0,2,2],.45,atol=1.e-10)
        poisoned=aux.copy(deep=True);poisoned.training_target.values[-1,2,2]=5.
        with pytest.raises(DAGError,match="Future target"):
            run(replace(c,auxiliaries=(poisoned,)),a,b)
    with pytest.raises(DAGError,match="bracketed"):
        run(c,a,dict(b,parameters={key:[str(time[-1]+np.timedelta64(15,"m"))]}))
    with pytest.raises(DAGError) as identical:
        run(c,a,dict(b,parameters={key:list(map(str,time))}))
    assert identical.value.trace[-1]["executed"] is False
    # A raw reopened product with machine-looking fit labels is not an executed producer.
    with pytest.raises(DAGError,match="actual verified"):
        run(replace(c,sources=(EcoDataBundle(first),)),dict(b,parents=["source:0"]))
