"""Selected-height horizontal operations retain real physical support only."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_selected_kriging_level_consumers import HEIGHT, U3, O3, base, readback
from test_workflow_spatial_gap49 import FINE, TIME

TARGET=(.37,.76,1.15,1.58)


@pytest.mark.parametrize("downstream",["raster_task.spatial.bilinear","spatial.median_filter"])
def test_actual_one_metre_level_feeds_only_the_real_horizontal_operation(downstream):
    c,p=base(TARGET if downstream.startswith("raster_task") else FINE)
    a=operation("A",U3,["source:0"])
    b=operation("B",downstream,["A"])
    raw=run(c,a)
    pred=run(c,a,b)
    readback(pred)
    assert pred.x.attrs["spatial_semantics"]=="grid_estimate"
    assert "kriging_variance" in raw and "kriging_variance" not in pred
    plane=raw.x.sel(z=HEIGHT)
    if downstream=="spatial.median_filter":
        np.testing.assert_allclose(pred.x,median_filter(plane.values,size=3,mode="reflect"))
        assert abs(pred.x-plane).max().item()>.01
    else:
        np.testing.assert_allclose(pred.x,plane.interp(lat=list(TARGET),lon=list(TARGET)))
        with pytest.raises(DAGError,match="no new target coordinates"):
            run(replace(c,target_lat=FINE,target_lon=FINE),a,b)
        with pytest.raises(DAGError,match="inside the actual source footprint"):
            run(replace(c,target_lat=(.1,*TARGET)),a,b)
    modified=p.copy()
    modified.loc[0,"value"]+=5.
    moved=run(replace(c,observations=modified),a,b)
    assert abs(moved.x-pred.x).max().item()>.01
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)


def test_selected_kriging_and_independent_weighted_peer_match_height_units_epoch_and_identity():
    c,p=base()
    source=c.sources[0].dataset.assign_attrs(source_id="independent-kriging-target")
    yy,xx=np.meshgrid(source.lat.values,source.lon.values,indexing="ij")
    peer=xr.Dataset({"x":(("z","lat","lon"),(3+xx+4*yy)[None,:,:],
                               dict(source.x.attrs,spatial_semantics="point_estimate"))},
        coords=dict(lat=source.lat,lon=source.lon,time=source.time,
                    z=xr.DataArray([HEIGHT],dims="z",attrs={"units":"m"})),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-model",source_role="simulation"))
    c=replace(c,sources=(EcoDataBundle(source),EcoDataBundle(peer)))
    a=operation("A",O3,["source:0"])
    b=operation("B","fusion.primary_weighted_mean",["A","source:1"],primary_index=0,primary_share=.7)
    first=run(c,a)
    weighted=run(c,a,b)
    np.testing.assert_allclose(weighted.x,.7*first.x+.3*peer.x)
    assert "kriging_variance" not in weighted and "_mix_scale" not in weighted
    assert weighted.attrs["uncertainty_estimated"] in (False,0)
    pair,_=artifact(weighted,"weighted-same-height.nc","x")
    with xr.open_dataset(BytesIO(pair[1])) as file:
        assert file.z.item()==HEIGHT and file.z.attrs["units"]=="m"
        assert np.asarray(file.time.values,dtype="datetime64[ns]")==TIME
    wrong=peer.copy(deep=True)
    wrong.z.attrs.update(units="hPa",standard_name="air_pressure")
    with pytest.raises(DAGError,match="same explicit metre height"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(wrong))),a,b)
    wrong_clock=peer.assign_coords(time=peer.time+np.timedelta64(1,"h"))
    with pytest.raises(DAGError,match="same actual scalar time"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(wrong_clock))),a,b)
    duplicate=peer.assign_attrs(source_id=source.attrs["source_id"])
    with pytest.raises(DAGError,match="distinct source identities"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(duplicate))),a,b)
