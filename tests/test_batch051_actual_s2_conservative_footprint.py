"""Known exact S2 footprint with genuine raw area values, no centre substitution."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run

V="B2"
OP="spatial.conservative"

@pytest.mark.parametrize("operator",[OP,"spatial.regrid.conservative"])
def test_verified_S2_area_coarsening_retains_exact_registered_destination_bounds(operator):
    ys=37.55+np.arange(8)*.00015
    xs=-123.46+np.arange(8)*.00017
    y,x=ys.reshape(4,2).mean(axis=1),xs.reshape(4,2).mean(axis=1)
    j,k=np.indices((8,8))
    stamp=np.datetime64("2025-09-12T19:10")
    obs=xr.Dataset({V:(("lat","lon"),.22+.016*k+.024*j+.009*j*k/2.,
        dict(units="1",physical_variable="sentinel2_blue_surface_reflectance",spatial_semantics="cell_mean",
        physical_definition="same blue-band reflectance averaged over actual mapped source pixels",temporal_semantics="instantaneous",data_kind="continuous"))},
        coords=dict(lat=ys,lon=xs,time=xr.DataArray(stamp,attrs=dict(time_basis="UTC"))),
        attrs=dict(source_id="actual calibrated finer-area optical view",source_role="measured",crs="EPSG:4326",time_basis="UTC"))
    dst=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="reviewed geometry only optical patch"))
    for ds in (obs,dst):
        for ax in ("lat","lon"):
            p=ds[ax].values;step=(p[1]-p[0])/2.
            ds[ax+"_bounds"]=((ax,"bnds"),np.c_[p-step,p+step]);ds[ax].attrs["bounds"]=ax+"_bounds"
    c=AlgorithmContext((EcoDataBundle(obs),),V,"continuous",tuple(y),tuple(x),parameters={"target_grid":dst})
    g=graph(("actual",operator,["source:0"],{}))
    o=run(c,g).data.dataset
    ay=overlap_weights(grid_edges(obs,"lat"),grid_edges(dst,"lat"),True)
    ax=overlap_weights(grid_edges(obs,"lon"),grid_edges(dst,"lon"))
    np.testing.assert_allclose(o[V],ay@obs[V].values@ax.toarray().T,rtol=0,atol=1e-7)
    for label in ("lat_bounds","lon_bounds"):
        np.testing.assert_array_equal(o[label],dst[label])
    assert o[V].attrs["source_role"]=="model_estimate"
    assert o.time.values==stamp
    (path,payload),_=artifact(o,"same_bounded_S2_area_optical_geometry.nc",V)
    with xr.open_dataset(BytesIO(payload)) as nc:
        for label in (V,"time","lat_bounds","lon_bounds"):
            np.testing.assert_array_equal(nc[label],o[label])
    broken=dst.copy(deep=True);broken.lon_bounds.values[0,1]+=.00004;broken.lon_bounds.values[1,0]+=.00004
    with pytest.raises(ValueError,match="aligned 2x2 area"):
        run(replace(c,parameters={"target_grid":broken}),g)
    alias=obs.copy(deep=True);alias[V].attrs["spatial_semantics"]="point_estimate"
    with pytest.raises(ValueError,match="source-area support"):
        run(replace(c,sources=(EcoDataBundle(alias),)),g)
