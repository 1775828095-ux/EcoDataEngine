"""A live independent quality-aware prediction can form a sample mean, not areal truth."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch029_qa_native_nearest_snapshot import fixture

Q="fusion.quality_aware"
M="spatial.xarray_mean"
A=("actual_qa",Q,["source:0","source:1"],{})
B=("independent_actual_aggregate",M,["actual_qa"],{})
V="pm25"

def local():
    c=fixture()
    c=replace(c,sources=tuple(EcoDataBundle(s.dataset.assign_attrs(source_role="model_estimate")) for s in c.sources))
    d=c.sources[0].dataset
    y=tuple(d.lat.values.reshape(-1,2).mean(1));x=tuple(d.lon.values.reshape(-1,2).mean(1))
    target=xr.Dataset(coords=dict(lat=list(y),lon=list(x)),attrs=dict(crs="EPSG:4326"))
    return replace(c,target_lat=y,target_lon=x,parameters={**c.parameters,"target_grid":target})

def test_actual_qa_arithmetic_sample_mean_has_separate_model_and_measurement_effects():
    c=local()
    a=run(c,graph(A)).data.dataset
    b=run(c,graph(A,B)); z=b.data.dataset
    # QA stores float32 predictions; normalize the independent oracle and
    # allow one output ULP globally, not a change in the averaging kernel.
    oracle=a[V].values.astype(float).reshape(4,2,4,2).mean((1,3))
    ulp=float(np.spacing(np.abs(z[V].values).max()))
    np.testing.assert_allclose(z[V],oracle,rtol=0,atol=ulp)
    proof=backend_report(b,M)
    assert proof["verified_qa_centre_sample_mean"] and proof["destination_area_statistic_verified"] is False
    assert z[V].attrs["spatial_statistic"]=="sample_mean" and z[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    assert "fusion_uncertainty" not in z
    m=c.sources[0].dataset.copy(deep=True);m[V].values[-3:,-3:]+=.81
    raw=c.observations.copy(deep=True);raw.loc[0,"value"]+=.59
    p=run(replace(c,sources=(EcoDataBundle(m),c.sources[1])),graph(A,B)).data.dataset
    q=run(replace(c,observations=raw),graph(A,B)).data.dataset
    assert float(abs(z[V]-p[V]).max())>.02 and float(abs(z[V]-q[V]).max())>.018
    with xr.open_dataset(BytesIO(artifact(z,"B47-confirmed-sample-mean.nc",V)[0][1])) as on_disk:
        np.testing.assert_array_equal(on_disk[V],z[V])
        np.testing.assert_array_equal(on_disk.time,a.time)
        assert on_disk[V].attrs["spatial_statistic"]=="sample_mean"
        assert on_disk[V].attrs["areal_support_status"]=="unverified_centre_estimate"
        archived=on_disk.load()
    raw_after=replace(c,sources=(EcoDataBundle(archived),),parameters={"spatial_semantics":"cell_mean"},
        target_lat=tuple(z.lat.values.reshape(2,2).mean(1)),target_lon=tuple(z.lon.values.reshape(2,2).mean(1)))
    with pytest.raises(ValueError,match="cell_mean|areal"):
        run(raw_after,graph(("no_area_forging","spatial.regrid.conservative",["source:0"],{})))

def test_actual_sample_mean_refuses_area_promise_and_wrong_original_fit_time():
    c=local()
    with pytest.raises(ValueError,match="cannot certify complete equal-area cells"):
        run(c,graph(A,(B[0],M,[A[0]],{"ape_complete_cells":True})))
    shifted=c.observations.assign(time=pd.to_datetime(c.observations.time)+pd.Timedelta(minutes=18))
    with pytest.raises(ValueError,match="timestamp"):
        run(replace(c,observations=shifted),graph(A,B))
