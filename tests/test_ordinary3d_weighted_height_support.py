"""Inverse variance may use genuinely calibrated same-height 3-D Kriging, not its model variance."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

H = 350.
FRAME = "same fixture orthometric height frame"
UTC = np.datetime64("2025-05-21T11:00:00","ns")
ITEM = "temperature"
A = "station.pykrige_ordinary3d"
B = "fusion.uncertainty_weighted"
NODES = [dict(id="A",algorithm=A,parents=["source:0"],parameters={}),
         dict(id="B",algorithm=B,parents=["A","source:1"],parameters={})]


def graph(one=False,sigma="uncertainty"):
    nodes=NODES[:1] if one else [NODES[0],dict(NODES[1],parameters={"uncertainty_variable":sigma})]
    return dict(nodes=nodes,output=nodes[-1]["id"])


@pytest.fixture
def data():
    y=38.2+np.arange(3)*.09
    x=110.1+np.arange(4)*.07
    r,xx=np.indices((3,4))
    ds=xr.Dataset({ITEM:(("lat","lon"),281.4+.24*r+.38*xx,dict(
        units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
        spatial_semantics="grid_estimate",time_basis="UTC"))},
        coords=dict(lat=y,lon=x,time=xr.DataArray(UTC,attrs={"time_basis":"UTC"})),
        attrs=dict(source_id="modelled-station-krige-plane",crs="EPSG:4326",vertical_datum=FRAME,time_basis="UTC"))
    a=np.array([0,0,0,1,1,2,2,2,1])
    b=np.array([0,1,3,0,2,0,1,3,3])
    z=230.+np.array([0,2,4,1,3,5,2,7,4])*37.
    values=280.+a*.37+b*.31+.004*z+.16*np.sin(a+b)
    observations=pd.DataFrame(dict(latitude=y[a],longitude=x[b],value=values,z=z,
        elevation_unit="m",split="train",unit="K",time=pd.Timestamp(UTC).tz_localize("UTC")))
    observations.attrs.update(vertical_unit="m",vertical_datum=FRAME,time_basis="UTC")
    c=AlgorithmContext((EcoDataBundle(ds),),ITEM,"continuous",target_lat=tuple(y),target_lon=tuple(x),
        observations=observations,parameters=dict(observation_crs="EPSG:4326",observation_time_basis="UTC",
                                                   target_z=[H],vertical_unit="m"))
    native,_=execute_field_graph(graph(one=True),platform_registry(),c)
    assert native.z.attrs["vertical_datum"]==FRAME
    peer=native[[ITEM]].copy(deep=True).assign_attrs(source_id="separate-independent-height-estimate")
    peer[ITEM].values+=.41
    attrs=dict(units="K",physical_variable="air_temperature",spatial_semantics="point_estimate",
               temporal_semantics="instantaneous",time_basis="UTC",uncertainty_kind="standard_deviation")
    peer["uncertainty"]=(native[ITEM].dims, (.21+.02*r+.017*xx)[None,:,:],attrs)
    cal=xr.Dataset({"uncertainty":(native[ITEM].dims,(.15+.014*r+.011*np.indices((3,4))[1])[None,:,:],attrs)},
        coords=native.coords,attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="separate earlier error study",
            ecodata_resource_role="output_uncertainty",ecodata_resource_for=ds.attrs["source_id"],
            ecodata_resource_variable=ITEM,uncertainty_for_algorithm=A,
            ecodata_resource_provenance="independent_calibration",calibration_end="2024-08-30"))
    return c,native,peer,cal



def ctx(orig,peer,cal=None,observations=None):
    return replace(orig,sources=(orig.sources[0],EcoDataBundle(peer)),
        observations=orig.observations if observations is None else observations,
        parameters=dict(orig.parameters,workflow_uncertainty_candidates=(cal,) if cal is not None else ()))


def test_exact_height_independent_sigma_round_trip_and_A_effect(data):
    c,a,b,s=data
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    q=pipe.run_graph(ctx(c,b,s),graph(),auto_bridge=False)
    p,qv = s.uncertainty.values**-2,b.uncertainty.values**-2
    expected=(p*a[ITEM].values+qv*b[ITEM].values)/(p+qv)
    result=q.data.dataset
    (_,raw),_=artifact(result,"tested-height.nc",ITEM)
    with xr.open_dataset(BytesIO(raw)) as read:
        assert read.z.item()==H and read.z.attrs["units"]=="m" and read.z.attrs["vertical_datum"]==FRAME
        assert read.time.values==UTC
        np.testing.assert_allclose(read[ITEM],expected)
        np.testing.assert_allclose(read.uncertainty,(p+qv)**-.5)
    obs=c.observations.copy(deep=True); obs.loc[3,"value"]+=1.17
    alt=pipe.run_graph(ctx(c,b,s,obs),graph(),auto_bridge=False).data.dataset
    assert np.max(np.abs(alt[ITEM].values-result[ITEM].values))>.15


@pytest.mark.parametrize("fault,expected", [
    ("feet","same height coordinate scale"),
    ("datum","same explicit vertical datum"),
    ("missing_unit","explicit physical length coordinate units"),
    ("training_feet","compatible metre units"),
    ("training_bad_datum","different or unverified vertical datums"),
    ("model_variance","Missing evidenced output uncertainty"),
])
def test_height_or_variance_cannot_be_mislabeled_as_independent_sigma(data,fault,expected):
    c,a,b,s=data
    obs=c.observations.copy(deep=True)
    sigma="uncertainty"
    if fault=="feet": b=b.assign_coords(z=b.z.assign_attrs(units="ft"))
    elif fault=="datum": b=b.assign_coords(z=b.z.assign_attrs(vertical_datum="different height frame"))
    elif fault=="missing_unit": s=s.assign_coords(z=s.z.assign_attrs(units=""))
    elif fault=="training_feet": obs["elevation_unit"]="ft"
    elif fault=="training_bad_datum": obs.attrs["vertical_datum"]="other unrelated vertical datum"
    else:
        b=b.assign(kriging_variance=b.uncertainty**2)
        sigma="kriging_variance"
        s=None
    with pytest.raises(ValueError,match=expected):
        execute_field_graph(graph(sigma=sigma),platform_registry(),ctx(c,b,s,obs))


def test_desktop_validated_observation_metadata_reaches_the_runtime(data):
    from ecodata.algorithms.platform_search import make_context
    from ecodata.desktop.workflow_resources import _observations
    from ecodata.io.structures import table_dataset

    c, _, _, _ = data
    primary=c.sources[0].dataset
    frame=c.observations.copy(deep=True)
    frame["variable"]="air_temperature"
    raw=table_dataset(frame,crs="EPSG:4326")
    raw.attrs.update(vertical_datum=FRAME,vertical_unit="m",time_basis="UTC",
                     temporal_semantics="instantaneous",source_role="measured")
    raw.z.attrs.update(units="m",vertical_datum=FRAME)
    observed=_observations(raw,primary,ITEM,single_epoch=True)
    request=dict(task="temporal",variable=ITEM,unit="K",semantic_type="continuous",
                 target_lat=c.target_lat,target_lon=c.target_lon,parameters=c.parameters)
    runtime,_,_=make_context([("primary",primary),("observations",observed)],request)
    assert runtime.observations.attrs["z_units"]=="m"
    assert runtime.observations.attrs["z_vertical_datum"]==FRAME
    np.testing.assert_array_equal(runtime.observations.z,frame.z)
    result,_=execute_field_graph(graph(one=True),platform_registry(),runtime)
    assert result.z.attrs["vertical_datum"]==FRAME
