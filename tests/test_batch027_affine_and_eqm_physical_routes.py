"""Actual earlier paired temperatures and native UTC spatial/temporal effects."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_raster_pchip_scoped_interval import ctx, hour, VAR, X, Y, L, C

AFFINE="bias.prior_series_affine"
ORDINARY="raster_task.station.pykrige_ordinary"
IDW="raster_task.fusion.idw"
SEMANTIC="temporal.semantic"
RESAMPLE="temporal.semantic_resample"
QDM="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
PCHIP="raster_task.pchip"
RASTER_LINEAR="temporal.raster_linear"


def physical_grid(start,n,*,reference=False,instantaneous=False):
    out=hour(n)
    t=pd.date_range(start,periods=n,freq="h")
    clock=dict(out.time.attrs)
    out=out.assign_coords(time=t)
    out.time.attrs.update(clock)
    out["time_bounds"]=(("time","edges"),np.stack([t.values,(t+pd.Timedelta(hours=1)).values],axis=1))
    out.time.encoding["units"]=out.time_bounds.encoding["units"]="hours since 2000-01-01"
    k=np.arange(n,dtype=float)
    dy,dx=np.indices((len(L),len(X))); slope=.31*dy+.44*dx+.073*dx*dy
    v=(282.4+.85*np.sin(k*.157+.21)+.67*np.cos(k*.043)+.0014*k if reference else
       279.8+1.05*np.sin(k*.148)+.55*np.cos(k*.081)+.0019*k)
    out[VAR].values[:]=v[:,None,None]+slope[None]+(.037*np.sin(dx)[None] if reference else 0.)
    out[VAR].attrs.update(physical_definition="hourly air temperature at sampled grid centre")
    out.attrs.update(source_id="independent-earlier-grid-temp-027" if reference else "native-temp-archive-027",
                     source_role="measured" if reference else "simulation",time_basis="UTC")
    if instantaneous:
        out=out.drop_vars("time_bounds")
        out.time.attrs.pop("bounds",None)
        out[VAR].attrs.update(temporal_semantics="instantaneous",physical_definition="instantaneous air temperature at sampled grid centre")
    return out


def pair(app,hist,reference):
    assert np.array_equal(hist.time.values,reference.time.values)
    assert hist.attrs["source_id"]==app.attrs["source_id"]!=reference.attrs["source_id"]
    assert hist.time.values[-1]<app.time.values[0]
    return dict(training_reference=reference[VAR].assign_attrs(split="train"),
                historical_simulation=hist[VAR].assign_attrs(split="train"),
                calibration_source_id=app.attrs["source_id"])


def calibration(op=EQM,source="source:0"):
    return ("bias",op,[source],dict(adjustment_kind="+",nquantiles=10))


@pytest.mark.parametrize("i,B",[(5,ORDINARY),(20,IDW)])
def test_005_020_actual_affine_native_single_utc_date_then_raster(i,B):
    earlier=physical_grid("2022-06-01",240)
    gauge=physical_grid("2022-06-01",240,reference=True)
    a=physical_grid("2025-07-01T09",1)
    for data in (a,earlier,gauge):
        # Independent synthetic piecewise-constant areal fields: their actual
        # cell means equal the value on every sublocation in the declared cell.
        data[VAR].attrs.update(spatial_semantics="cell_mean",
                              physical_definition="mean hourly temperature over the complete piecewise-constant native cell")
        for axis in ("lat","lon"):
            values=data[axis].values; width=(values[1]-values[0])/2
            name=axis+"_cell_edges"
            data[name]=((axis,"spatial_edges"),np.column_stack([values-width,values+width]))
            data[axis].attrs["bounds"]=name
    slope,offset=np.polyfit(earlier[VAR].values.ravel(),gauge[VAR].values.ravel(),1)
    fit=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset)),
                  attrs=dict(calibration_source_id=a.attrs["source_id"],training_end=str(earlier.time.values[-1]),unit="K"))
    c=replace(ctx(a),parameters=dict(fitted_state=fit))
    A=("affine",AFFINE,["source:0"],{})
    parent=run(c,graph(A)).data.dataset
    np.testing.assert_allclose(parent[VAR],a[VAR]*slope+offset,rtol=0,atol=1e-10)
    route=graph(A,("spatial",B,["affine"],{}))
    result=run(c,route)
    final=result.data.dataset
    assert final[VAR].dims==("lat","lon") and final.time.dims==() and final.time.values==a.time.values[0]
    np.testing.assert_array_equal(final.time_bounds.values,a.time_bounds.values[0])
    assert final.attrs["calibration_signature"]=="prior_series_affine"
    assert final[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert not backend_report(result,B).get("destination_area_statistic_verified",True)
    shifted=a.copy(deep=True);shifted[VAR].values[:]+=.66
    out=run(replace(c,sources=(EcoDataBundle(shifted),)),route).data.dataset
    np.testing.assert_allclose(out[VAR]-final[VAR],.66*slope,rtol=0,atol=1e-8)
    two=physical_grid("2025-07-01T09",2)
    with pytest.raises(ValueError,match="Explicit single labelled raster time"):
        run(replace(c,sources=(EcoDataBundle(two),)),route)
    netcdf(final,VAR)


def test_056_real_eqm_output_then_exact_temporal_semantic_six_hour_intervals():
    hist,ref,a=physical_grid("2022-06-01",240),physical_grid("2022-06-01",240,reference=True),physical_grid("2025-07-01",48)
    c=replace(ctx(a),parameters=pair(a,hist,ref))
    eq=calibration()
    temporal=("aggregate",RESAMPLE,["bias"],dict(target_time_frequency="6h"))
    fitted=run(c,graph(eq)).data.dataset
    output=run(c,graph(eq,temporal)).data.dataset
    expected=fitted[VAR].values.reshape(8,6,len(L),len(X)).mean(axis=1)
    np.testing.assert_allclose(output[VAR],expected,rtol=0,atol=1e-10)
    grouped=a.time_bounds.values.reshape(8,6,2)
    np.testing.assert_array_equal(output.time_bounds.values,np.column_stack([grouped[:,0,0],grouped[:,-1,1]]))
    assert output[VAR].attrs["units"]=="K" and output[VAR].attrs["temporal_semantics"]=="interval_mean"
    assert output.attrs["bias_adjustment_applied"]==EQM
    bigger=a.copy(deep=True);bigger[VAR].values[7,2,3]+=.83
    changed=run(replace(c,sources=(EcoDataBundle(bigger),)),graph(eq,temporal)).data.dataset
    delta=(changed[VAR]-output[VAR]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[1,2,3]] and delta[1,2,3]>.05
    netcdf(output,VAR)


def test_062_actual_eqm_single_supported_window_then_real_pchip_numeric():
    hist,ref,a=physical_grid("2022-06-01",240),physical_grid("2022-06-01",240,reference=True),physical_grid("2025-07-01",1)
    c=replace(ctx(a),parameters=pair(a,hist,ref))
    eq=calibration()
    pchip=("shape",PCHIP,["bias"],{})
    p=run(c,graph(eq)).data.dataset
    result=run(c,graph(eq,pchip)).data.dataset
    expected=PchipInterpolator(X,PchipInterpolator(L,p[VAR].values[0],axis=0)(Y),axis=1)(C)
    np.testing.assert_allclose(result[VAR],expected,rtol=0,atol=1e-10)
    assert result[VAR].dims==("lat","lon") and result.time.dims==() and result.time.values==a.time.values[0]
    assert np.isfinite(result[VAR]).all()
    assert result[VAR].values.min()>=p[VAR].values.min() and result[VAR].values.max()<=p[VAR].values.max()
    assert result.attrs["bias_adjustment_applied"]==EQM
    np.testing.assert_array_equal(result.time_bounds,a.time_bounds.values[0])
    changed=a.copy(deep=True);changed[VAR].values[0,2,2]+=.45
    updated=run(replace(c,sources=(EcoDataBundle(changed),)),graph(eq,pchip)).data.dataset
    assert np.max(abs(updated[VAR]-result[VAR])).item()>.1
    netcdf(result,VAR)


def test_071_equally_qualified_instantaneous_eqm_then_real_temporal_bracket_only():
    hist=physical_grid("2022-06-01",240,instantaneous=True)
    ref=physical_grid("2022-06-01",240,reference=True,instantaneous=True)
    app=physical_grid("2025-07-01",6,instantaneous=True)
    target=app.time.values[1:]+np.timedelta64(-30,"m")
    c=replace(ctx(app),parameters=dict(pair(app,hist,ref),raster_target_times=[str(t) for t in target]))
    eq=calibration()
    temporal=("between",RASTER_LINEAR,["bias"],{})
    fit=run(c,graph(eq)).data.dataset
    final=run(c,graph(eq,temporal)).data.dataset
    expected=(fit[VAR].values[:-1]+fit[VAR].values[1:])/2.
    np.testing.assert_allclose(final[VAR],expected,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(final.time.values,target)
    assert "time_bounds" not in final and final[VAR].attrs["temporal_semantics"]=="instantaneous"
    assert final.time.attrs.get("timezone")=="UTC"
    assert final.attrs["bias_adjustment_applied"]==EQM
    raw=app.copy(deep=True);raw[VAR].values[2,2,2]+=.58
    changed=run(replace(c,sources=(EcoDataBundle(raw),)),graph(eq,temporal)).data.dataset
    values=(changed[VAR]-final[VAR]).values
    assert np.argwhere(abs(values)>1e-10).tolist()==[[1,2,2],[2,2,2]]
    netcdf(final,VAR)
    wrong=physical_grid("2025-07-01",6)
    bad=replace(c,sources=(EcoDataBundle(wrong),),parameters=dict(
        pair(wrong,physical_grid("2022-06-01",240),physical_grid("2022-06-01",240,reference=True)),
        raster_target_times=[str(t) for t in target]))
    with pytest.raises(ValueError,match="interval mean|instantaneous"):
        run(bad,graph(eq,temporal))
    outside=replace(c,parameters=dict(c.parameters,raster_target_times=[
        str(app.time.values[0]-np.timedelta64(30,"m"))]))
    with pytest.raises(ValueError,match="anchors bracketing"):
        run(outside,graph(eq,temporal))


def test_014_bounded_semantic_aggregation_then_qdm_against_independent_earlier_aggregate_oracle():
    early=physical_grid("2022-05-01",288)
    gauge=physical_grid("2022-05-01",288,reference=True)
    app=physical_grid("2025-07-01",96)
    upstream=("semantic",SEMANTIC,["source:0"],dict(target_time_frequency="6h"))
    early_agg=run(ctx(early),graph(upstream)).data.dataset
    reference_agg=run(ctx(gauge),graph(upstream)).data.dataset
    assert early_agg.sizes["time"]==48 and reference_agg.sizes["time"]==48
    assert np.array_equal(early_agg.time_bounds.values,reference_agg.time_bounds.values)
    assert np.all(np.diff(early_agg.time_bounds.values,axis=1)==np.timedelta64(6,"h"))
    prior=dict(historical_simulation=early.assign_attrs(split="train"),
               training_reference=gauge.assign_attrs(split="train"))
    region=replace(ctx(app),parameters=dict(prior_resources=prior))
    oracle=replace(ctx(app),parameters=pair(app,early_agg,reference_agg))
    qdm=("bias",QDM,["semantic"],dict(nquantiles=10,adjustment_kind="+",replay_training_prefix=True))
    predicted=run(region,graph(upstream,qdm)).data.dataset
    parent=run(ctx(app),graph(upstream)).data.dataset
    assert predicted.attrs["bias_adjustment_applied"]==QDM and predicted[VAR].shape==(16,6,6)
    assert np.all(np.diff(predicted.time_bounds.values,axis=1)==np.timedelta64(6,"h"))
    assert predicted[VAR].attrs["temporal_semantics"]=="interval_mean" and predicted[VAR].attrs["units"]=="K"
    direct=run(replace(oracle,sources=(EcoDataBundle(parent),)),graph(calibration(QDM))).data.dataset
    np.testing.assert_allclose(predicted[VAR],direct[VAR],rtol=0,atol=1e-10)
    new=app.copy(deep=True);new[VAR].values[8,2,3]+=.8
    moved=run(replace(region,sources=(EcoDataBundle(new),)),graph(upstream,qdm)).data.dataset
    fresh=run(ctx(new),graph(upstream)).data.dataset
    direct_after=run(replace(oracle,sources=(EcoDataBundle(fresh),)),graph(calibration(QDM))).data.dataset
    np.testing.assert_allclose(moved[VAR],direct_after[VAR],rtol=0,atol=1e-10)
    assert abs(float((moved[VAR]-predicted[VAR]).values[1,2,3]))>.05
    netcdf(predicted,VAR)
