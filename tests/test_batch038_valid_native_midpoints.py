"""Root B38 witness draft. Run only after B37 release and B38 exact freeze."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch035_two_source_verified_visible_time import fixture as with_independent_visible_models, execute
from test_batch035_median_gp_quality_time import ctx, known_day, VAR
from test_batch021_history_output_directions import graph,netcdf,run


def test_021_actual_two_sources_visible_then_real_temperature_unit_change():
    c,g,t=with_independent_visible_models(False)
    a=g["nodes"][0]
    b=dict(id="U",algorithm="units.harmonize",parents=["V"],parameters={"target_unit":"degC"})
    connected=dict(nodes=[a,b],output="U")
    scope=replace(c,model_constraints={**c.model_constraints,"unit":"K","output_unit":"degC"})
    up=execute(c,dict(nodes=[a],output="V")).data.dataset
    audited=execute(scope,connected)
    out=audited.data.dataset
    assert [n["algorithm"] for n in audited.report["graph"]["nodes"]]==["fusion.visible_anchor_residual","units.harmonize"]
    np.testing.assert_allclose(out[VAR],up[VAR]-273.15,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(out.time,t)
    fine,coarse=c.sources
    shifted=fine.dataset.copy(deep=True);shifted[VAR].values[1,2,2]+=1.8
    moved=execute(replace(scope,sources=(EcoDataBundle(shifted),coarse)),connected).data.dataset
    assert float((moved[VAR]-out[VAR]).isel(time=2,lat=2,lon=2))==pytest.approx(1.26)
    coarse_alt=coarse.dataset.copy(deep=True);coarse_alt[VAR].values[3]+=2.7
    real_peer=execute(replace(scope,sources=(fine,EcoDataBundle(coarse_alt))),connected).data.dataset
    np.testing.assert_allclose((real_peer[VAR]-out[VAR]).isel(time=3),2.7,rtol=0,atol=1e-9)
    raw,_,_=export_dataset_as(out,"temperature-of-actual-connected-visible-anchors","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as read:
        xr.testing.assert_allclose(read[VAR],out[VAR])
        np.testing.assert_array_equal(read.time,t)
        assert read[VAR].attrs["units"] in {"degC","°C"}
    invalid=coarse.dataset.copy(deep=True).assign_attrs(source_id=fine.dataset.attrs["source_id"])
    with pytest.raises(ValueError,match="independently identified"):
        execute(replace(scope,sources=(fine,EcoDataBundle(invalid))),connected)
    outside=replace(scope,parameters={"raster_target_times":[str(t[0]-np.timedelta64(10,'m')),*map(str,t)]})
    with pytest.raises(ValueError,match="bracketed by both"):
        execute(outside,connected)
    print(json.dumps(dict(case=21,A_fine_only_changed_B_C=1.26,A_coarse_only_changed_B_C=2.7,netcdf=True)))


def test_036_true_spatial_cubic_gap_then_calendar_stat_consumes_a():
    # Small true midnight-to-midnight daily means; one original interior hole.
    d=known_day("2024-02-01",6)
    d[VAR].attrs.update(spatial_semantics="grid_estimate",
        physical_definition="A grid centre estimate of temperature over each actual full UTC day")
    d[VAR].values[1,2,2]=np.nan
    a=("A","reconstruction.grid_gap_cubic",["source:0"],{"grid_gap_recovery":True})
    b=("B","temporal.xclim_statistics",["A"],{"target_frequency":"3D","statistic":"mean",
                                 "temporal_semantics":"interval_mean","ape_complete_periods":True})
    c=ctx(d)
    pa=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    expected=pa[VAR].values.reshape(2,3,*pa[VAR].shape[1:]).mean(axis=1)
    np.testing.assert_allclose(out[VAR],expected,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,[[d.time_bounds.values[0,0],d.time_bounds.values[2,1]],
                                                  [d.time_bounds.values[3,0],d.time_bounds.values[5,1]]])
    shifted=d.copy(deep=True);shifted[VAR].values[1,1:4,1:4]+=1.
    changed=run(replace(c,sources=(EcoDataBundle(shifted),)),graph(a,b)).data.dataset
    delta=(changed[VAR]-out[VAR]).values
    assert delta[0,2,2]>.16 and np.max(abs(delta[1]))<1e-10
    candidate=d.copy(deep=True);candidate[VAR].values[1,0,0]=np.nan
    with pytest.raises(ValueError,match="interior|boundary|Incomplete|finite"):
        run(replace(c,sources=(EcoDataBundle(candidate),)),graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=36,A_true_cubic_donor_only_B_change_at_original_hole=float(delta[0,2,2]),netcdf=True)))


def test_complete_original_daily_grid_remains_usable_after_cubic_scope():
    d=known_day("2024-02-01",6)
    d[VAR].attrs.update(spatial_semantics="grid_estimate",
        physical_definition="A grid centre estimate of temperature over each actual full UTC day")
    a=("A","reconstruction.grid_gap_cubic",["source:0"],{"grid_gap_recovery":True})
    b=("B","temporal.xclim_statistics",["A"],{"target_frequency":"3D","statistic":"mean",
                                 "temporal_semantics":"interval_mean","ape_complete_periods":True})
    result=run(ctx(d),graph(a,b))
    x=result.data.dataset
    np.testing.assert_allclose(x[VAR],d[VAR].values.reshape(2,3,*d[VAR].shape[1:]).mean(axis=1),atol=1e-9,rtol=0)
    first=next(row for row in result.report["trace"] if row["operation"]=="reconstruction.grid_gap_cubic")
    assert any(v["metadata"].get("report",{}).get("analytic_identity") for v in first["outputs"].values())
    assert "grid_gap_recovered" not in x


def test_076_real_bilinear_target_centres_then_actual_xclim_period():
    d=known_day("2024-02-07",6)
    d[VAR].attrs.update(spatial_semantics="grid_estimate",
        physical_definition="An actual full UTC day model temperature at each original support location")
    y=tuple((d.lat.values[:-1]+d.lat.values[1:])/2);x=tuple((d.lon.values[:-1]+d.lon.values[1:])/2)
    c0=ctx(d)
    c=replace(c0,target_lat=y,target_lon=x)
    a=("A","raster_task.spatial.bilinear",["source:0"],{})
    b=("B","temporal.xclim_statistics",["A"],{"target_frequency":"3D","statistic":"mean",
                                 "temporal_semantics":"interval_mean","ape_complete_periods":True})
    want=d[VAR].interp(lat=list(y),lon=list(x))
    verified=run(c,graph(a,b))
    out=verified.data.dataset
    receipt=next(x for x in verified.report["trace"] if x["operation"]=="raster_task.spatial.bilinear")
    assert any(v["metadata"].get("report",{}).get("actual_native_daily_spatial_planes")==6 for v in receipt["outputs"].values())
    np.testing.assert_allclose(out[VAR],want.values.reshape(2,3,len(y),len(x)).mean(axis=1),atol=1e-9,rtol=0)
    modified=d.copy(deep=True);modified[VAR].values[1,2,2]+=1.2
    delta=(run(replace(c,sources=(EcoDataBundle(modified),)),graph(a,b)).data.dataset[VAR]-out[VAR]).values
    assert delta[0,1,1]==pytest.approx(.1) and np.max(abs(delta[1]))==0.
    netcdf(out,VAR)
    print(json.dumps(dict(case=76,A_raw_only_B_affected_cells_pre_period=int(np.count_nonzero(abs(delta)>1e-12)),netcdf=True)))
