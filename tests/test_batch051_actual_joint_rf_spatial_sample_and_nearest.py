"""Two independently locked exact spatial roles using verified joint RF."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import xarray as xr

from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import log
from test_batch048_actual_station_rf_and_gap_roles import V
from test_batch050_joint_rf_and_detail_sample_statistics import JOINT,grid,setup
from test_batch050_verified_detail_targets_and_background_noops import scope


def test_068_joint_actual_sample_min_uses_values_not_areal_minima():
    c,d,o=setup()
    b=("B","spatial.xarray_min",[JOINT[0]],{})
    q=replace(c,parameters={**c.parameters,"target_grid":grid(d)})
    a=run(c,graph(JOINT)).data.dataset
    z=run(q,graph(JOINT,b)).data.dataset
    expected=np.min(a[V].values.reshape(3,2,3,2),axis=(1,3))
    np.testing.assert_allclose(z[V],expected,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(z.time,a.time)
    actual=run(replace(q,observations=o.assign(value=o.value+.73)),graph(JOINT,b)).data.dataset
    dx=float(abs(actual[V]-z[V]).max());assert dx>.7
    with xr.open_dataset(BytesIO(artifact(z,"actual-joint-model-centre-sample-min.nc",V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],z[V])
        assert uses_unverified_centre_support(nc,V) and nc[V].attrs["spatial_statistic"]=="sample_min"
    log(case=68,A_only_B_delta_ug_m3=dx,actual_native_sample_minimum=True,netcdf=True)


def test_008_actual_native_joint_RF_then_true_distinct_nearest_target():
    c,d,o=setup()
    y=np.linspace(float(d.lat[0])+.025,float(d.lat[-1])-.02,4)
    x=np.linspace(float(d.lon[0])+.031,float(d.lon[-1])-.028,5)
    g=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved distinct regional centre grid"))
    q=replace(c,target_lat=tuple(y),target_lon=tuple(x),parameters={**c.parameters,"target_grid":g})
    b=("B","spatial.nearest",[JOINT[0]],{})
    original=run(c,graph(JOINT)).data.dataset
    z=run(q,graph(JOINT,b)).data.dataset
    np.testing.assert_allclose(z[V].values,original[V].sel(lat=g.lat,lon=g.lon,method="nearest").values,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(z.time,original.time)
    ydata=run(replace(q,observations=o.assign(value=o.value+.73)),graph(JOINT,b)).data.dataset
    delta=float(abs(ydata[V]-z[V]).max());assert delta>.7
    different=g.assign_coords(time=xr.DataArray(original.time.values+np.timedelta64(17,"m"),attrs={"time_basis":"UTC"}))
    assert "UTC" in scope(replace(q,parameters={**q.parameters,"target_grid":different}),JOINT,b)["reason"]
    assert scope(replace(q,observations=o.assign(split="holdout")),JOINT,b)["category"]!="no_new_information"
    assert uses_unverified_centre_support(z,V)
    netcdf(z,V)
    log(case=8,A_only_B_delta_ug_m3=delta,original_RFA_centres=36,different_nearest_target_centres=20,netcdf=True)
