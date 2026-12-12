"""Model estimates may supply numerics, never replace separate measured cohorts."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured
from test_batch045_recovered_native_surface_edk import fixture,VAR
from test_batch046_eqm_edk_independent_exact_utc import case


def test_weather_forest_is_live_gp_drift_with_second_measured_cohort():
    c,d,old,_,_=rf()
    s=measured(d)
    a=("A","fusion.station_rf_weather",["source:0"],{})
    b=("B","fusion.gp_residual",["A"],dict(gp_length_scale_m=18000.,gp_signal_std=.81,gp_noise_std=.15))
    def ctx(x,y):return replace(c,observations=x,parameters={**c.parameters,"gp_independent_station_observations":y})
    z=run(ctx(old,s),graph(a,b)).data.dataset
    x=old.copy(deep=True);x.loc[6:10,"value"]+=.91
    y=s.copy(deep=True);y.loc[5:9,"value"]+=.73
    assert float(abs(z[V]-run(ctx(x,s),graph(a,b)).data.dataset[V]).max())>.025
    assert float(abs(z[V]-run(ctx(old,y),graph(a,b)).data.dataset[V]).max())>.025
    with pytest.raises(ValueError,match="exact independent"):
        run(ctx(old,s.assign(time=s.time+pd.Timedelta(minutes=23))),graph(a,b))
    s.loc[0,"station_id"]=old.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(ctx(old,s),graph(a,b))
    netcdf(z,V)


@pytest.mark.parametrize("method",["nearest","eqm"])
def test_truly_bounded_native_or_strict_earlier_instant_as_background_model(method):
    if method=="nearest":
        c,d,o,_,_=fixture("linear")
        a=("A","reconstruction.grid_gap_nearest",["source:0"],dict(grid_gap_recovery=True,grid_gap_interior_only=True))
    else:
        c,d,o,aa,_=case()
        a=("A",aa[1],aa[2],aa[3])
    c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
              parameters={k:w for k,w in c.parameters.items() if k!="target_grid"})
    b=("B","fusion.station_rf_background",["A"],{})
    true=run(c,graph(a,b));z=true.data.dataset
    assert backend_report(true,b[1])["actual_upstream_background_model"]==a[1]
    x=d.copy(deep=True);x[VAR].values[0,1:4,1:4]+=4.71
    a1=run(replace(c,sources=(EcoDataBundle(x),)),graph(a,b)).data.dataset
    n=o.copy(deep=True);n.loc[4:8,"value"]+=.89
    b1=run(replace(c,observations=n),graph(a,b)).data.dataset
    assert min(float(abs(a1[VAR]-z[VAR]).max()),float(abs(b1[VAR]-z[VAR]).max()))>.02
    np.testing.assert_array_equal(z.time,d.time.values[0])
    with pytest.raises(ValueError):
        run(replace(c,observations=n.assign(split="holdout")),graph(a,b))
    netcdf(z,VAR)


def test_live_residual_main_field_is_a_real_separate_stack_feature():
    from ecodata.algorithms.workflow_station_ports import checked_observation_parent
    from ecodata.io.structures import table_dataset

    c,d,o,_,_=rf()
    d=d[[V]].copy(deep=True)
    d[V].attrs.update(physical_definition="Same-UTC original modeled particulate mass concentration at grid centres",
                      data_kind="continuous",spatial_semantics="grid_estimate")
    y,x=np.indices(d[V].shape)
    met=xr.Dataset(dict(humidity=(d[V].dims,42.+y+.3*x+.11*x*y,
                   dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous",data_kind="continuous"))),
                  coords=d[V].coords,attrs=dict(crs="EPSG:4326",source_id="separate original hour relative humidity",time_basis="UTC"))
    def st(f):
        return EcoDataBundle(checked_observation_parent(table_dataset(f,crs="EPSG:4326").assign_attrs(f.attrs),field_metadata={}))
    q=replace(c,sources=(EcoDataBundle(d),st(o),EcoDataBundle(met)),auxiliaries=(),observations=None,parameters={},
              model_constraints={})
    a=("A","fusion.residual",["source:0","source:1"],{})
    b=("B","scale.semantic_stack",["A","source:2"],{})
    main=run(q,graph(a,b)).data.dataset
    np.testing.assert_allclose(main[V],run(q,graph(a)).data.dataset[V],atol=1e-10,rtol=0)
    assert "residual_correction" not in main.feature.values
    t=o.copy(deep=True);t.loc[6:11,"value"]+=.81
    change=run(replace(q,sources=(q.sources[0],st(t),q.sources[2])),graph(a,b)).data.dataset
    assert float(abs(main.feature_stack-change.feature_stack).max())>.02
    wrong=met.assign_coords(time=met.time.values+np.timedelta64(19,"m"))
    wrong.time.attrs["time_basis"]="UTC"
    with pytest.raises(ValueError,match="same UTC"):
        run(replace(q,sources=(*q.sources[:2],EcoDataBundle(wrong))),graph(a,b))
    netcdf(main,V)
