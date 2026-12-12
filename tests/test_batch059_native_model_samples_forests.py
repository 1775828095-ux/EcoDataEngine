"""Live point interpolation from model values never manufactures measured stations."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.verified_native_sample_forest import SAMPLES,PREDICTOR
from ecodata.algorithms.native_weather_feature import ACTUAL
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf
from test_batch059_distinct_natural_neighbor_weather import temperature

def setup(n):
 if n==28:
  c,d,_,o,aux,v=temperature()
  d.attrs.update(source_role='simulation',source_id='controlled-native-original-model-regional-temperature')
  config={'feature_groups':{'weather':['wind']},'observation_crs':'EPSG:4326'}
 else:
  c,d,o,_,_=rf()
  v=c.variable;aux=None;config={'observation_crs':'EPSG:4326'}
 low,top=float(d.lat.min()),float(d.lat.max())
 west,east=float(d.lon.min()),float(d.lon.max())
 y,x=np.meshgrid(np.linspace(low+.009,top-.009,6),np.linspace(west+.009,east-.009,6),indexing='ij')
 t=d.time
 p=xr.Dataset(coords=dict(lat=('point',y.flatten()),lon=('point',x.flatten()),time=t),
       attrs=dict(crs='EPSG:4326',source_role='target_geometry',source_id='separate-approved-model-query-point-lattice',time_basis='UTC'))
 g=xr.Dataset(coords=dict(lat=np.linspace(low+.016,top-.016,5),lon=np.linspace(west+.017,east-.017,5),time=t),
       attrs=dict(crs='EPSG:4326',source_role='target_geometry',source_id='separate-approved-output-centre-grid',time_basis='UTC'))
 if aux is not None:aux=aux.interp(lat=g.lat,lon=g.lon)
 use=o.latitude.between(float(g.lat.min()),float(g.lat.max())) & o.longitude.between(float(g.lon.min()),float(g.lon.max()))
 assert use.sum()>=7
 c=replace(c,sources=tuple(map(EcoDataBundle,(d,p,g))),observations=o.loc[use],auxiliaries=(aux,) if aux is not None else (),
        target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**config,'target_grid':g})
 return c,d,p,g,v


def chain(n):
    return (("A","bridge.grid_to_points",["source:0","source:1"],{"method":"linear"}),
            ("G","bridge.points_to_grid",["A","source:2"],{"method":"linear"}),
            ("B","fusion.station_rf_weather" if n==28 else "fusion.station_rf_background",["G"],{}))


@pytest.mark.parametrize("n",[28,39])
def test_live_sample_model_prediction_is_numerical_and_retains_role(n):
    c,d,p,g,v=setup(n);a,x,b=chain(n)
    sample=run(c,graph(a));field=sample.data.dataset[v]
    assert backend_report(sample,a[1])[SAMPLES]["count"]==field.size==36
    assert field.attrs["spatial_semantics"]=="point_estimate" and field.attrs["source_role"]=="model_estimate"
    mapped=run(c,graph(a,x));assert backend_report(mapped,x[1])[PREDICTOR]["target_geometry"]==g.attrs["source_id"]
    out=run(c,graph(a,x,b));b1=out.data.dataset
    if n==28:assert backend_report(out,b[1])[ACTUAL]=="bridge.points_to_grid"
    else:assert backend_report(out,b[1])[PREDICTOR]["target_geometry"]==g.attrs["source_id"]
    z=d.copy(deep=True);y,xs=np.indices(z[v].shape);z[v].values[:]+=1.39*np.sin(.91*xs+.61*y)
    changed=run(replace(c,sources=(EcoDataBundle(z),*c.sources[1:])),graph(a,x,b)).data.dataset
    assert abs(changed[v]-b1[v]).max().item()>.24
    assert b1.time.values==d.time.values and b1[v].attrs["source_role"]=="model_estimate"
    netcdf(b1,v)


@pytest.mark.parametrize("n,fault",[(28,"wrong-clock"),(39,"identical-geometry"),(28,"out-of-footprint"),
                                   (39,"protected-coords"),(39,"finite-shape-protected-original")])
def test_live_samples_reject_clock_extent_identity_and_hidden_holdout(n,fault):
    c,d,p,g,v=setup(n);a,x,b=chain(n)
    if fault=="wrong-clock":p=p.assign_coords(time=p.time+np.timedelta64(1,"m"))
    if fault=="identical-geometry":g=g.assign_attrs(source_id=p.attrs["source_id"])
    if fault=="out-of-footprint":g=g.assign_coords(lat=g.lat-.08)
    if fault=="protected-coords":p=p.assign_attrs(split="holdout")
    if fault=="finite-shape-protected-original":d=d.assign(partition=xr.DataArray("acceptance"))
    c=replace(c,sources=tuple(map(EcoDataBundle,(d,p,g))),target_lat=tuple(g.lat.values),
              parameters={**c.parameters,"target_grid":g})
    with pytest.raises(ValueError,match="modeled sample|original|footprint"):
        run(c,graph(a,x,b))
