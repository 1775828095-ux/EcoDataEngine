"""Finite native GP predicted centres and a distinct bounded raster Ordinary lattice."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR

A="fusion.gp_residual"
B="raster_task.station.pykrige_ordinary"
AA=("native_gp",A,["source:0"],{})
BA=("proper_ordinary",B,["native_gp"],{})
BB=("proper_ordinary",B,["source:0"],{})


def fixture():
    raw=physical_grid("2025-07-22T08",1,instantaneous=True).isel(time=0,drop=False)
    yy=np.linspace(float(raw.lat[0])+.026,float(raw.lat[-1])-.021,4)
    xx=np.linspace(float(raw.lon[0])+.033,float(raw.lon[-1])-.028,4)
    y,x=np.meshgrid(yy,xx,indexing="ij")
    i,j=np.indices(y.shape)
    o=pd.DataFrame(dict(station_id=[f'independent retained weather site {k}' for k in range(16)],
        latitude=y.ravel(),longitude=x.ravel(),time=pd.Timestamp(raw.time.values),
        value=(282.1+.35*i+.29*j+.097*i*j+.056*np.sin(.43*j+.91*i)).ravel(),
        variable="air_temperature",unit="K",split="train",source_role="measured",qc_flag="VALID"))
    o.attrs.update(source_id="separate-contained-current-measured-cohort",source_role="measured",
        temporal_semantics="instantaneous",crs="EPSG:4326",time_basis="UTC")
    gy=np.linspace(float(raw.lat[0])+.07,float(raw.lat[-1])-.071,4)
    gx=np.linspace(float(raw.lon[0])+.065,float(raw.lon[-1])-.053,5)
    p=xr.Dataset(coords=dict(lat=gy,lon=gx),attrs=dict(crs="EPSG:4326",source_id="separate-approved-geometry"))
    q=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(gy),tuple(gx),observations=o,
        model_constraints=dict(unit="K"),parameters=dict(observation_crs="EPSG:4326",
        gp_noise_std=.21,gp_length_scale_m=13000.,gp_signal_std=.81,target_grid=p))
    return q,raw,o,p


def test_actual_native_gp_numeric_moves_distinct_ordinary_grid():
    c,raw,obs,target=fixture()
    routed=run(c,graph(AA,BA))
    z=routed.data.dataset
    rp=backend_report(routed,A)
    assert rp["native_gp_kept_original_centres"] and rp["independent_raster_ordinary_targets"]
    assert backend_report(routed,B)["boundary_extended_pixels"]==0
    # Compare against independent context handoff: the original GP grid was
    # actually fit first, followed by a second new/approved geometry.
    gy,gx=tuple(raw.lat.values),tuple(raw.lon.values)
    native=xr.Dataset(coords=dict(lat=raw.lat,lon=raw.lon),attrs=dict(crs="EPSG:4326"))
    first=run(replace(c,target_lat=gy,target_lon=gx,parameters={**c.parameters,"target_grid":native}),graph(AA)).data
    ex=run(replace(c,sources=(first,),observations=None),graph(BB)).data.dataset
    np.testing.assert_allclose(z[VAR],ex[VAR],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(z.lat,target.lat);np.testing.assert_array_equal(z.lon,target.lon)
    assert z.time.ndim==0 and z.time.values==raw.time.values and z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert "residual_gp_std" not in z
    p=raw.copy(deep=True);p[VAR].values[-3:,-3:]+=.89
    f=run(replace(c,sources=(EcoDataBundle(p),)),graph(AA,BA)).data.dataset
    q=obs.copy(deep=True);q.loc[5,"value"]+=.65
    g=run(replace(c,observations=q),graph(AA,BA)).data.dataset
    assert float(abs(z[VAR]-f[VAR]).max())>.7
    assert float(abs(z[VAR]-g[VAR]).max())>.07
    with xr.open_dataset(BytesIO(artifact(z,"exact-verified-distinct-native-gp-ordinary.nc",VAR)[0][1])) as r:
        np.testing.assert_array_equal(r.time,raw.time)
        np.testing.assert_array_equal(r[VAR],z[VAR])


@pytest.mark.parametrize("kind,expected",[
    ("outside","inside the finite native"),("wrong_target_clock","target UTC differs"),
    ("wrong_site_clock","exact UTC"),("held_site","exact UTC"),("held_target","not scoring"),
    ("cohort_looks_like_model","separately identified"),("has_values_not_geometry","geometry only"),
    ("same_geometry","no new information"),("protected_native","no averages, layers or scoring"),("wrong_unit","quantity, unit"),
])
def test_native_gp_distinct_ordinary_refuses_reused_geometry_or_invalid_observations(kind,expected):
    c,raw,obs,g=fixture()
    if kind=="outside":
        y=g.lat.values.copy();y[0]=float(raw.lat[0])-.04
        c=replace(c,target_lat=tuple(y),parameters={**c.parameters,"target_grid":g.assign_coords(lat=y)})
    elif kind=="wrong_target_clock":
        new=g.assign_coords(time=raw.time.values+np.timedelta64(13,"m"))
        new.time.attrs["time_basis"]="UTC"
        c=replace(c,parameters={**c.parameters,"target_grid":new})
    elif kind=="wrong_site_clock":
        c=replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=12)))
    elif kind=="held_site":
        c=replace(c,observations=obs.assign(partition=["acceptance"]+["train"]*(len(obs)-1)))
    elif kind=="held_target":
        c=replace(c,parameters={**c.parameters,"target_grid":g.assign_attrs(split="test")})
    elif kind=="cohort_looks_like_model":
        q=obs.copy();q.attrs["source_id"]=raw.attrs["source_id"].upper()
        c=replace(c,observations=q)
    elif kind=="has_values_not_geometry":
        c=replace(c,parameters={**c.parameters,"target_grid":g.assign(fake_numeric=(("lat","lon"),np.zeros((4,5))))})
    elif kind=="same_geometry":
        n=g.assign_coords(lat=raw.lat.reset_coords(drop=True),lon=raw.lon.reset_coords(drop=True))
        c=replace(c,target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values),parameters={**c.parameters,"target_grid":n})
    elif kind=="protected_native":
        c=replace(c,sources=(EcoDataBundle(raw.assign_attrs(split="holdout")),))
    else:
        c=replace(c,observations=obs.assign(unit="mm"))
    with pytest.raises(ValueError,match=expected):
        run(c,graph(AA,BA))
