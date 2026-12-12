"""A spatial hole, absent model day and all-missing feature vector are not equivalent."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_gap_prediction import PriorGridForest
from ecodata.core.schemas import EcoDataBundle
from test_batch003_forest_skip import V as FVC, scientific_case
from test_batch033_native_model_whole_missing_day import V, fixture, execute, node, B, RULE, GAP


def test_nearest_same_day_only_leaves_absent_day_to_daily_recovery(tmp_path):
    first="reconstruction.grid_gap_nearest"
    c,model=fixture(first)
    a=node("a",first,"source:0",grid_gap_recovery=True)
    site=node("site",RULE,"a",series_kind="daily_precipitation")
    b=node("b",B,"site")
    actual=execute(c,a)
    assert actual[V].isel(time=GAP).isnull().all().item()
    assert actual.grid_gap_recovered.sum().item()==1
    before=execute(replace(c,model_constraints={"output_unit":"mm/day"}),a,site)
    finished=execute(c,a,site,b)
    assert finished[V].isel(time=GAP).item()==pytest.approx(before[V].isel(time=GAP-1).item())
    assert finished.grid_gap_recovered.sum().item()==2
    u=model.copy(deep=True);u[V].values[GAP-1]+=.6
    v=replace(c,sources=(EcoDataBundle(u),))
    assert execute(v,a,site,b)[V].isel(time=GAP).item()-finished[V].isel(time=GAP).item()==pytest.approx(.6)
    bypass=dict(site,parents=["source:0"])
    np.testing.assert_allclose(execute(v,bypass,b)[V].isel(time=GAP),execute(c,bypass,b)[V].isel(time=GAP))
    q=model.copy(deep=True);q[V].values[GAP-1,2,1]=np.nan
    with pytest.raises(DAGError,match="sparse isolated"):
        execute(replace(c,sources=(EcoDataBundle(q),)),a,site,b)
    out=tmp_path/"actual-complementary-spatial-and-daily.nc"
    finished.to_netcdf(out)
    with xr.open_dataset(out) as back:
        np.testing.assert_array_equal(back.time_bounds,model.time_bounds)
        np.testing.assert_allclose(back[V],finished[V])


@pytest.mark.parametrize("kind",["no_current","only_feature_not_seen_in_training","partly_seen"])
def test_prior_forest_does_not_replace_total_missing_application_information(kind):
    c,_=scientific_case()
    target=c.sources[0].dataset.copy(deep=True)
    features=c.auxiliaries[0].copy(deep=True)
    day=target.time.values[2]
    target[FVC].loc[dict(time=day)]=np.nan
    # Every feature is absent except one. A value in a feature the model never
    # encountered while fitting is not an available predictor.
    if kind=="only_feature_not_seen_in_training":
        cutoff=np.datetime64(features.attrs["training_end"])
        features["rain"].loc[dict(time=slice(None,cutoff))]=np.nan
    elif kind=="partly_seen":
        features["rain"].loc[dict(time=day)]=np.nan
    features["lai"].loc[dict(time=day)]=np.nan
    if kind=="no_current":
        features["rain"].loc[dict(time=day)]=np.nan
    a=replace(c,sources=(EcoDataBundle(target),),auxiliaries=(features,))
    if kind=="partly_seen":
        features["lai"].values[12,2,2]=.8
    r=PriorGridForest().run(a)
    p=r.data.dataset
    assert np.isfinite(p[FVC].isel(time=1).values[4,4])  # existing live valid covariate path
    count=1 if kind=="partly_seen" else 0
    assert np.isfinite(p[FVC].sel(time=day)).sum().item()==count
    assert p.prior_grid_forest_recovered.sel(time=day).sum().item()==count
    assert r.report["application_cells_with_no_real_covariates_retained"]==target.sizes["lat"]*target.sizes["lon"]-count
    with xr.open_dataset(BytesIO(p.to_netcdf())) as nc:
        np.testing.assert_array_equal(nc[FVC].values,p[FVC].values)
