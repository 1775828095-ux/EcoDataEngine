"""Grid→points retains actual predictions; MetPy uses separate measured residuals."""
from dataclasses import replace
from io import BytesIO
import json

from metpy.interpolate import interpolate_to_points
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.open_source_stations import station_inputs
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,shape

A="bridge.grid_to_points"
B="station.metpy_linear"
ROLE="metpy_point_independent_observations"


def fixture(phase=0):
    raw,_,_=shape("spatial.regrid.nearest",phase)
    num=np.array([2.46,2.91,3.28,3.77,4.06,4.43,4.81,5.27])+.016*phase
    ii=raw.lat.values[0]+num*(raw.lat.values[1]-raw.lat.values[0])
    jj=raw.lon.values[0]+num[[7,3,1,4,6,0,2,5]]*(raw.lon.values[1]-raw.lon.values[0])
    location=xr.Dataset(coords=dict(lat=("point",ii),lon=("point",jj),time=raw.time),
             attrs=dict(crs="EPSG:4326",source_role="target_geometry",
                 source_id="approved original same-clock point locations",time_basis="UTC"))
    pts=np.array([.18,1.34,5.73,6.89])
    lat0,lon0=float(raw.lat.min()),float(raw.lon.min())
    y0,x0=np.meshgrid(pts,pts,indexing="ij")
    i=np.arange(y0.size).reshape(y0.shape)
    y=lat0+(y0+.013*np.sin(i+phase))*(raw.lat.values[1]-raw.lat.values[0])
    x=lon0+(x0+.013*np.cos(i+phase))*(raw.lon.values[1]-raw.lon.values[0])
    measured=pd.DataFrame(dict(latitude=y.ravel(),longitude=x.ravel(),
        station_id=[f"physical-retained-instrument-{phase}-{j}" for j in range(y.size)],
        time=pd.Timestamp(raw.time.values),value=284.9+.029*i.ravel()+.29*np.sin(.3*i.ravel()+phase),
        unit="K",variable="air_temperature",qc_flag="VALID",split="train"))
    measured.attrs.update(source_id="other physical measured deployment",source_role="measured",crs="EPSG:4326",
                         time_basis="UTC",temporal_semantics="instantaneous")
    c=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(location)),VAR,"continuous",observations=None,
                        model_constraints={"unit":"K"},parameters={ROLE:measured})
    return c,raw,location,measured,("A",A,["source:0","source:1"],{"method":"linear"}),("B",B,["A"],{})


def at_measured(source,measured):
    return source[VAR].interp(lat=xr.DataArray(measured.latitude.values,dims="s"),
                              lon=xr.DataArray(measured.longitude.values,dims="s"),method="linear")


@pytest.mark.parametrize("phase",[0,1])
def test_actual_A_values_used_at_points_and_independent_measured_residual(phase):
    c,d,g,m,a,b=fixture(phase)
    p=run(c,graph(a)).data.dataset
    r=run(c,graph(a,b));z=r.data.dataset
    br=backend_report(r,B)
    assert br["independent_measured_residual_on_same_original_points"] and br["backend"]=="MetPy"
    assert br["parent_numeric_values_used"] and br["outside_station_hull_fraction"]==0
    assert z[VAR].dims==("point",) and z.time.values==d.time.values
    assert z[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(z.metpy_point_live_background,p[VAR])
    np.testing.assert_array_equal(z.lat,p.lat);np.testing.assert_array_equal(z.lon,p.lon)
    cc=replace(c,sources=(EcoDataBundle(p),),observations=m,
               parameters={"paired_target":True,"observation_crs":"EPSG:4326"})
    _,_,_,_,fit,query,_,_=station_inputs(cc)
    residual=m.value.values-at_measured(d,m).values
    expectation=interpolate_to_points(fit,residual,query,interp_type="linear")
    np.testing.assert_allclose(z.metpy_point_measured_residual,expectation,rtol=0,atol=1e-10)
    np.testing.assert_allclose(z[VAR],p[VAR]+expectation,rtol=0,atol=1e-10)
    # Change pixels that supply the observed output query only. The separate
    # supplemental samples at B's actual physical instruments do not change.
    d2=d.copy(deep=True);d2[VAR].values[3:5,3:5]+=1.35
    np.testing.assert_array_equal(at_measured(d,m),at_measured(d2,m))
    u=run(replace(c,sources=(EcoDataBundle(d2),c.sources[1])),graph(a,b)).data.dataset
    np.testing.assert_array_equal(u.metpy_point_measured_residual,z.metpy_point_measured_residual)
    m2=m.copy(deep=True);m2.loc[4:9,"value"]+=.88
    v=run(replace(c,parameters={ROLE:m2}),graph(a,b)).data.dataset
    da=float(abs(u[VAR]-z[VAR]).max());db=float(abs(v[VAR]-z[VAR]).max())
    assert da>.56 and db>.25
    _,binary=artifact(z,"same-utc-actual-model-points-and-measured-residual.nc",VAR)[0]
    with xr.open_dataset(BytesIO(binary)) as f:
        for k in (VAR,"metpy_point_live_background","metpy_point_measured_residual","point","lat","lon","time"):
            np.testing.assert_array_equal(f[k],z[k])
    print("STATION50V3 "+json.dumps(dict(method=A,variant=phase,A_only=da,B_only=db,NC=True,
         identical_residual_while_A_queries_change=True,verified_UTC=str(z.time.values),oracle=float(abs(z.metpy_point_measured_residual.values-expectation).max()))))


@pytest.mark.parametrize("phase",[0,1])
def test_same_physical_legacy_geometry_is_not_numerical(phase):
    c,d,_,m,a,b=fixture(phase)
    c=replace(c,observations=m,parameters={"paired_target":True,"observation_crs":"EPSG:4326"})
    old=run(c,graph(a,b)).data.dataset
    d2=d.copy(deep=True);d2[VAR].values[3:5,3:5]+=1.35
    p=replace(c,sources=(EcoDataBundle(d2),c.sources[1]))
    assert float(abs(run(p,graph(a)).data.dataset[VAR]-run(c,graph(a)).data.dataset[VAR]).max())>.56
    r=run(p,graph(a,b)).data.dataset
    np.testing.assert_array_equal(old[VAR],r[VAR])
    n=m.copy(deep=True);n.loc[4:9,"value"]+=.88
    only=run(replace(c,observations=n),graph(a,b)).data.dataset
    b1=float(abs(only[VAR]-old[VAR]).max())
    assert b1>.25
    print("POINT_BEFORE "+json.dumps(dict(method=A,variant=phase,new_A_delta=0.,old_B= b1)))


@pytest.mark.parametrize("bad,reason",[
 ("clock","same quantity, units and verified UTC"), ("unit","same quantity, units and verified UTC"),
 ("role","explicit independent measured provenance"),("held","protected stations"),
 ("protected geometry","verified modeled points"),("identity","independent actual measured rows"),
 ("claimed point","live model point product"),("incompatible footprint","independent measured hull"),
 ("nearest","actual verified modeled points"),
])
def test_actual_point_residual_refuses_wrong_resources(bad,reason):
    c,d,g,m,a,b=fixture()
    m=m.copy(deep=True)
    if bad=="clock":m.time+=pd.Timedelta(minutes=13)
    if bad=="unit":m.unit="degC"
    if bad=="role":m.attrs["source_role"]="simulation"
    if bad=="held":m["partition"]="train";m.loc[2,"partition"]="holdout"
    if bad=="protected geometry":g=g.assign_attrs(split="holdout")
    if bad=="identity":m.attrs["source_id"]=d.attrs["source_id"]
    if bad=="incompatible footprint":
        m.latitude=m.latitude*.3+float(d.lat.mean())*.7
        m.longitude=m.longitude*.3+float(d.lon.mean())*.7
    if bad=="nearest":a=(*a[:3],dict(method="nearest"))
    c=replace(c,sources=(c.sources[0],EcoDataBundle(g)),parameters={ROLE:m})
    if bad=="claimed point":
        actual=run(c,graph(a)).data.dataset
        c=replace(c,sources=(EcoDataBundle(actual),))
        with pytest.raises(ValueError,match=reason):run(c,graph(("B",B,["source:0"],{})))
    else:
        with pytest.raises(ValueError,match=reason):run(c,graph(a,b))
