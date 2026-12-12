"""Exact supported station-centre roles and value-preserving proven no-ops."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch041_qa_affine_distinct_measurements import setup as qa, V, P, U, T
from test_batch046_independent_station_gp import setup as station


RF="fusion.station_rf_weather"
BILINEAR="spatial.bilinear"
RFA=("actual_complete_RF",RF,["source:0"],{})


def rf():
    c,d,o,_=qa()
    gy=d.lat.values;gx=d.lon.values
    j,k=np.indices(d[V].shape)
    f=xr.Dataset(dict(wind=(("lat","lon"),2.9+.12*j+.068*k+.019*j*k,
                                dict(units="m s-1",temporal_semantics="instantaneous")),
                      temperature=(("lat","lon"),280.+.89*j+.65*k,
                                dict(units="K",temporal_semantics="instantaneous"))),
                coords=dict(lat=gy,lon=gx,time=d.time),
                attrs=dict(source_id="independent physically defined forecast meteorology",crs="EPSG:4326",time_basis="UTC"))
    o=o.copy(deep=True);o["split"]="train"
    c=replace(c,sources=(EcoDataBundle(d),),auxiliaries=(f,),observations=o,target_lat=tuple(gy),target_lon=tuple(gx),
        model_constraints={"unit":U,"nonnegative":True},
        parameters=dict(observation_crs="EPSG:4326",feature_groups={"weather":["wind","temperature"]}))
    final=xr.Dataset(coords=dict(lat=np.linspace(gy[0]+.025,gy[-1]-.02,4),
                                  lon=np.linspace(gx[0]+.031,gx[-1]-.028,5)),
                    attrs=dict(crs="EPSG:4326",source_id="separate actual destination geometry"))
    return c,d,o,f,final


def exact_case(i):
    if i==2:
        c,d,_,_=qa()
        a=("A","fusion.quality_aware",["source:0","source:1"],{})
    elif i in {3,10,16}:
        op={3:"station.metpy_barnes",10:"station.metpy_natural_neighbor",16:"station.pykrige_regression"}[i]
        c,*_,a,_=station(op)
    else:
        c,*_=rf()
        a=RFA
    method={2:"nearest",3:"nearest",10:"nearest",16:"cubic",71:"cubic",81:"linear"}
    if i==68:
        b=("B","raster_task.nonnegative",[a[0]],{})
    else:
        b=("B",f"reconstruction.grid_gap_{method[i]}",[a[0]],dict(grid_gap_recovery=True))
    return c,a,b


@pytest.mark.parametrize("index",[2,3,10,16,68,71,81])
def test_already_complete_actual_same_utc_field_is_not_needlessly_reexecuted(index):
    c,a,b=exact_case(index)
    actual=run(c,graph(a)).data.dataset
    assert actual[V].dims==("lat","lon") and np.isfinite(actual[V]).all()
    with pytest.raises(ValueError) as skip:
        run(c,graph(a,b))
    feedback=failure_feedback(skip.value)
    assert feedback["category"]=="no_new_information"
    proof=feedback["no_operation"]
    assert proof["executed"] is False and proof["preserved_source_index"]==0
    assert proof.get("kept_values",proof.get("retained_values"))==actual[V].size
    assert proof["verified_epoch"]==str(actual.time.values)
    if index==71:
        for wrong in ({"raster_target_times":[str(actual.time.values+np.timedelta64(1,"h"))]},
                      {"timestamps":[str(actual.time.values+np.timedelta64(1,"h"))]},
                      {"target_grid":actual.assign_coords(lat=actual.lat+.005)}):
            try:
                run(replace(c,parameters={**c.parameters,**wrong}),graph(a,b))
            except ValueError as rejected:
                assert failure_feedback(rejected)["category"]!="no_new_information"
    if index!=68:
        # A detached complete-looking snapshot with no active A does not yet
        # pass the edge's scientific proof just by imitating metadata.
        c=replace(c,sources=(EcoDataBundle(actual),))
        with pytest.raises(ValueError) as raw:
            run(c,graph((b[0],b[1],["source:0"],b[3])))
        assert failure_feedback(raw.value)["category"]!="no_new_information"


def test_weather_rf_keeps_actual_native_points_then_bilinear_uses_different_targets():
    c,d,o,aux,g=rf()
    q=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    b=("actual_bilinear",BILINEAR,[RFA[0]],{})
    prior=run(c,graph(RFA)).data.dataset
    exact=run(q,graph(RFA,b))
    z=exact.data.dataset
    assert backend_report(exact,RF)["kept_RF_native_before_bilinear"]
    np.testing.assert_allclose(z[V],prior[V].interp(lat=g.lat,lon=g.lon),atol=1e-9,rtol=0)
    np.testing.assert_array_equal(z.time,prior.time)
    m=o.copy(deep=True);m.loc[6:10,"value"]+=.83
    newer=run(replace(q,observations=m),graph(RFA,b)).data.dataset
    assert float(abs(newer[V]-z[V]).max())>.08
    assert z[V].attrs["source_role"]=="model_estimate"
    assert z[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    with xr.open_dataset(BytesIO(artifact(z,"RF-native-then-actual-bilinear.nc",V)[0][1])) as p:
        np.testing.assert_array_equal(p[V],z[V])
        np.testing.assert_array_equal(p.time,prior.time)
        assert p[V].attrs["areal_support_status"]=="unverified_centre_estimate"


@pytest.mark.parametrize("kind,expected",[
    ("target","inside the actual native grid"),("target_time","UTC differs"),
    ("aux_time","Covariate and observation windows differ"),("same_covariate","verified distinct measured"),
    ("protected_observation","verified distinct measured"),
])
def test_weather_rf_rejects_wrong_exact_roles_before_native_bilinear(kind,expected):
    c,d,o,f,g=rf()
    if kind=="target":
        g=g.assign_coords(lat=np.r_[float(d.lat[0])-.021,g.lat.values[1:]])
    if kind=="target_time":
        g=g.assign_coords(time=d.time.values+np.timedelta64(15,"m"))
        g.time.attrs["time_basis"]="UTC"
    if kind=="aux_time":
        c=replace(c,auxiliaries=(f.assign_coords(time=f.time.values+np.timedelta64(17,"m")),))
    if kind=="same_covariate":
        c=replace(c,auxiliaries=(f.assign_attrs(source_id=d.attrs["source_id"]),))
    if kind=="protected_observation":
        c=replace(c,observations=o.assign(partition=["acceptance"]+["train"]*(len(o)-1)))
    q=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    with pytest.raises(ValueError,match=expected):
        run(q,graph(RFA,("B",BILINEAR,[RFA[0]],{})))
