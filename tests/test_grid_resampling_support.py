"""A changed cell-centre interpolation cannot become a new area average."""
import numpy as np
import xarray as xr
import pytest

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SemanticError
from ecodata.spatial.regridding import GridRegridder, RegridConfig

AXES = (30.25,30.75,31.25,31.75,32.25,32.75)
FIELD = "t"

def source(support):
    y,x=np.indices((len(AXES),len(AXES)))
    vals=280+.3*y+.2*x+.13*y*x
    out=xr.Dataset({FIELD:(("lat","lon"),vals,
        dict(units="K", data_kind="continuous",physical_variable="air_temperature"))},
        coords={"lat":list(AXES),"lon":np.asarray(AXES)+80},
        attrs={"crs":"EPSG:4326","spatial_semantics":support})
    if support=="cell_mean":
        out[FIELD].attrs["spatial_semantics"]=support
    return out

@pytest.mark.parametrize("mode",["nearest","bilinear"])
@pytest.mark.parametrize("support",["cell_mean","flux","cell_median"])
def test_changed_centers_do_not_inherit_areal_support(mode,support):
    dest=(30.5,31.5,32.5)
    ds=source(support)
    if support=="cell_median":
        ds[FIELD].attrs["spatial_statistic"]="median"
    config=RegridConfig(mode,dest,tuple(np.asarray(dest)+80),FIELD)
    adjusted=GridRegridder(config).apply(EcoDataBundle(ds)).data.dataset
    expected=ds[FIELD].interp(lat=list(dest),lon=np.asarray(dest)+80,
                             method="linear" if mode=="bilinear" else "nearest")
    # The provenance fix cannot change numerical values or create an invented footprint.
    np.testing.assert_allclose(adjusted[FIELD],expected)
    assert adjusted[FIELD].attrs["spatial_semantics"]=="grid_estimate"
    assert adjusted.attrs["spatial_semantics"]=="grid_estimate"
    assert adjusted[FIELD].attrs["source_spatial_semantics"]==support
    if support=="cell_median":
        assert adjusted[FIELD].attrs["spatial_statistic"]=="interpolated_median"
    with pytest.raises(SemanticError,match="Conservative regridding requires"):
        GridRegridder(RegridConfig("conservative", (30.7,32.3), (110.7,112.3), FIELD)).apply(
            EcoDataBundle(adjusted))
    unchanged=GridRegridder(RegridConfig(mode,AXES,tuple(np.asarray(AXES)+80),FIELD)).apply(EcoDataBundle(ds)).data.dataset
    assert unchanged[FIELD].attrs.get("spatial_semantics",unchanged.attrs["spatial_semantics"])==support
    np.testing.assert_allclose(unchanged[FIELD],ds[FIELD])


def test_nested_geographic_numeric_mean_can_bind_explicit_area_for_coarse_qp_only():
    from dataclasses import replace
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.dag import DAGError
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry

    def with_edges(n, val=None):
        edges=np.linspace(0,4,n+1)
        centres=(edges[1:]+edges[:-1])/2
        bounds=np.column_stack((edges[:-1],edges[1:]))
        ds=xr.Dataset(coords={"lat":centres+30,"lon":centres+110}, attrs={"crs":"EPSG:4326"})
        for axis,offset in [("lat",30),("lon",110)]:
            ds[axis+"_bounds"]=((axis,"bnds"),bounds+offset)
            ds[axis].attrs["bounds"]=axis+"_bounds"
        if val is not None:
            ds[FIELD]=(("lat","lon"),val, dict(units="K", spatial_semantics="cell_mean",
                    physical_variable="air_temperature", data_kind="continuous"))
        return ds
    y,x=np.indices((4,4))
    coarse=280+.9*y+.7*x+.25*y*x
    src=with_edges(8,np.repeat(np.repeat(coarse,2,axis=0),2,axis=1))
    middle=with_edges(4)
    measure=with_edges(2,np.array([[283.,284.],[281.,288.]]))
    ctx=AlgorithmContext((EcoDataBundle(src),),FIELD,"continuous",tuple(middle.lat.values),tuple(middle.lon.values),
                         model_constraints={"unit":"K"},parameters={"target_grid":middle,"coarse_reference":measure})
    a=dict(id="a",algorithm="spatial.xarray_mean",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="raster_task.coarse_consistency",parents=["a"],parameters={})
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    good=pipe.run_graph(ctx,{"nodes":[a,b],"output":"b"},auto_bridge=False)
    assert good.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert good.data.dataset[FIELD].attrs["spatial_semantics"]=="cell_mean"
    xr.testing.assert_equal(good.data.dataset.lat_bounds,middle.lat_bounds)
    # Vary fine values between unlike spherical areas: the ordinary
    # arithmetic mean no longer agrees with the actual area-weighted mean.
    working=src.copy(deep=True)
    working[FIELD].values[1,:]+=17
    wrong=replace(ctx,sources=(EcoDataBundle(working),))
    estimated=pipe.run_graph(wrong,{"nodes":[a],"output":"a"},auto_bridge=False).data.dataset
    assert estimated[FIELD].attrs["spatial_semantics"]=="grid_estimate"
    with pytest.raises(DAGError,match="same declared physical variable, unit and pixel support"):
        pipe.run_graph(wrong,{"nodes":[a,b],"output":"b"},auto_bridge=False)


@pytest.mark.parametrize("mode",["nearest","bilinear"])
def test_raster_wrapper_cannot_restore_area_claim_removed_by_backend(mode):
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.platform_search import platform_registry
    ds=source("cell_mean")
    dest=(30.5,31.5,32.5)
    p=platform_registry().get("raster_task.spatial."+mode)
    c=AlgorithmContext((EcoDataBundle(ds),),FIELD,"continuous",dest,tuple(np.asarray(dest)+80),
                       model_constraints={"unit":"K"})
    result=p.run(c)
    assert result.data.dataset[FIELD].attrs["spatial_semantics"]=="grid_estimate"
    assert result.data.dataset[FIELD].attrs["source_spatial_semantics"]=="cell_mean"
    assert result.report["destination_area_statistic_verified"] is False
