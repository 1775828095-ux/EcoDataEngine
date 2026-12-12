from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo_terrain_native_time import verify_encoder_time
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.s2_actual_optical_quantile import TOA_PROFILE, scope
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

V="elevation"
T=np.datetime64("2025-09-12T19:12:00","ns")
UTC={"timezone":"UTC","time_basis":"UTC"}


def timed(holes=False):
    j,k=np.indices((6,6))
    times=T+np.arange(5)*np.timedelta64(1,"h")
    terrain=381.2+.34*j+.18*k+.197*j*k+.34*np.sin(.45*j)*(np.arange(5)[:,None,None]+1.)
    d=xr.Dataset({V:(("time","lat","lon"),terrain,
        dict(units="m",physical_variable="surface_altitude",data_kind="continuous",
             spatial_semantics="grid_estimate",temporal_semantics="instantaneous"))},
         coords=dict(lat=37.8+j[:,0]*.0003,lon=-123.3+k[0]*.00034,time=("time",times,UTC)),
         attrs=dict(crs="EPSG:4326",source_role="model_estimate",source_id="explicit bounded terrain product",
                    workflow_member_token="same independently aligned terrain product",workflow_field_name=V,**UTC))
    if holes:
        d[V].values[2,3,3]=np.nan
    return d


@pytest.mark.parametrize("method",["temporal.raster_linear","temporal.raster_nearest"])
def test_live_terrain_consumer_verifies_actual_clock_and_values_without_endpoint_migration(method):
    data=timed()
    reg=platform_registry().get(method)
    raw=(EcoDataBundle(data),)
    def run(when):
        c=AlgorithmContext(raw,V,"continuous",parameters={"raster_target_times":[str(when)]})
        return reg.run(c).data
    exact=T+np.timedelta64(82 if method.endswith("linear") else 60,"m")
    z=run(exact)
    p=[dict(algorithm=method)]
    c=AlgorithmContext((z,),"galileo_embedding","continuous")
    verify_encoder_time(c,p,raw)
    wrong=run(T+np.timedelta64(5,"h"))
    with pytest.raises(ValueError,match="bracketed by original"):
        verify_encoder_time(replace(c,sources=(wrong,)),p,raw)
    if method.endswith("nearest"):
        near=run(T+np.timedelta64(64,"m"))
        with pytest.raises(ValueError,match="exact nearest UTC"):
            verify_encoder_time(replace(c,sources=(near,)),p,raw)
    with pytest.raises(ValueError,match="verified native estimate"):
        moved=z.dataset.assign(elevation=(z.dataset.elevation+.12).assign_attrs(z.dataset.elevation.attrs))
        verify_encoder_time(replace(c,sources=(EcoDataBundle(moved),)),p,raw)
    with pytest.raises(ValueError,match="verified original UTC"):
        verify_encoder_time(c,p,(EcoDataBundle(data.assign_attrs(split="holdout")),))


def test_narrow_native_terrain_interior_cubic_only_replaces_that_actual_model_cell():
    data=timed(holes=True)
    p=platform_registry().get("reconstruction.grid_gap_cubic")
    c=AlgorithmContext((EcoDataBundle(data),),V,"continuous",parameters=dict(grid_gap_recovery=True,grid_gap_interior_only=True))
    z=p.run(c).data.dataset
    np.testing.assert_array_equal(data[V].values[np.isfinite(data[V])],z[V].values[np.isfinite(data[V])])
    assert int(z.grid_gap_recovered.sum())==1 and bool(z.grid_gap_recovered.values[2,3,3])
    with xr.open_dataset(BytesIO(artifact(z,"actual_terrain_interior.nc",V)[0][1])) as out:
        xr.testing.assert_equal(out[V],z[V])
        xr.testing.assert_equal(out.grid_gap_recovered,z.grid_gap_recovered)
    invalid=data.copy(deep=True);invalid[V].values[2,0,2]=np.nan
    bad=[invalid,data.assign_attrs(split="acceptance"),data.assign_attrs(source_role="measured")]
    for f in bad:
        assert not p.compatibility(replace(c,sources=(EcoDataBundle(f),))).eligible


def test_xsdba_scaling_only_uses_previous_same_band_verified_toa_not_unrelated_or_duplicate_sources():
    native=timed()
    f=(native[V]/1000.).rename("B2")
    f.attrs=dict(native[V].attrs,units="1",physical_variable="sentinel2_blue_top_of_atmosphere_reflectance",
         physical_definition="controlled native blue TOA reflectance",radiometry_collection="COPERNICUS/S2_HARMONIZED",
         processing_level="L1C",radiometry_representation="toa_reflectance_fraction",toa_dn_scale=.0001,toa_dn_offset=0.)
    native=native.drop_vars(V).assign(B2=f)
    earlier=f.assign_coords(time=f.time-np.timedelta64(14,"D"))
    earlier.time.attrs.update(UTC)
    h=earlier.assign_attrs({**native.attrs,**f.attrs,"split":"train"})
    r=(earlier*.97).assign_attrs({**h.attrs,"source_id":"distinct earlier measured control","source_role":"measured"})
    c=AlgorithmContext((EcoDataBundle(native),),"B2","continuous")
    assert scope(c,r,h,f,"scaling")==TOA_PROFILE
    for x in (r.assign_attrs(processing_level="L2A"),r.assign_attrs(source_id=h.attrs["source_id"]),r.assign_attrs(split="holdout")):
        with pytest.raises(ValueError):
            scope(c,x,h,f,"scaling")
    assert scope(replace(c,variable=V),r,h,f,"scaling") is False
