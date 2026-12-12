"""The complete area composition is not a set of independent minima."""
from dataclasses import replace
import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch042_category_fractions_raster_nonnegative_noop import A, V, ctx, run

B="spatial.xarray_min"

def test_complete_category_vector_cannot_be_destroyed_by_independent_minima():
    c=ctx()
    raw=c.sources[0].dataset.copy(deep=True)
    raw[V].values[:,:2,:2]=1.
    raw[V].values[:,:2,2:4]=4.
    raw[V].values[:,2:4,:2]=8.
    raw[V].values[:,2:4,2:4]=1.
    a=dict(id="native_area_composition",algorithm=A,parents=["source:0"],parameters={})
    b=dict(id="ordinary_component_minimum",algorithm=B,parents=["source:0"],parameters={})
    source=run(replace(c,sources=(EcoDataBundle(raw),)),a).data.dataset
    np.testing.assert_allclose(source[V].sum("category"),1.,rtol=0,atol=1e-9)
    yy,xx=source.lat.values,source.lon.values
    axes=(tuple((yy[::2]+yy[1::2])/2),tuple((xx[::2]+xx[1::2])/2))
    # This actual coarser cell contains three separate pure classes; every
    # component minimum is zero, so the output would sum to zero, not one.
    assert float(source[V].isel(lat=slice(0,2),lon=slice(0,2)).min(("lat","lon")).sum("category").max())==0.
    old=replace(c,sources=(EcoDataBundle(source),),target_lat=axes[0],target_lon=axes[1],semantic_type="continuous")
    with pytest.raises(ValueError,match="Componentwise spatial minimum cannot preserve"):
        run(old,b)
    # A true single continuous scalar using a different physical meaning is
    # unaffected even though it is likewise dimensionless.
    scalar=source.isel(category=0,drop=True).copy(deep=True)
    j,k=np.indices(scalar[V].shape[-2:])
    scalar[V].values[:]=.2+.013*j+.015*k+.008*np.arange(scalar.sizes["time"])[:,None,None]
    scalar[V].attrs=dict(spatial_semantics="grid_estimate",physical_variable="fractional_vegetation_cover",units="1",data_kind="continuous",temporal_semantics="instantaneous")
    scalar.attrs.update(source_id="separate genuine scalar FVC model on the same audited geographic centers")
    z=run(replace(old,sources=(EcoDataBundle(scalar),)),b).data.dataset
    want=scalar[V].coarsen(lat=2,lon=2,boundary="exact").min().values
    np.testing.assert_allclose(z[V],want,rtol=0,atol=1e-10)
