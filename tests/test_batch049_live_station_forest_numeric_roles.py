from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf, V, RFA


def measured(d):
    y,x=np.meshgrid(np.linspace(float(d.lat[0])+.025,float(d.lat[-1])-.027,4),
                    np.linspace(float(d.lon[0])+.039,float(d.lon[-1])-.025,4),indexing="ij")
    ii,jj=np.indices((4,4))
    t=pd.DataFrame(dict(station_id=[f"B original separate network {i}" for i in range(16)],
        latitude=y.ravel(),longitude=x.ravel(),value=(8.2+.47*ii+.55*jj+.08*ii*jj).ravel(),
        time=pd.Timestamp(d.time.values),variable=d[V].attrs["physical_variable"],unit=d[V].attrs["units"],
        source_role="measured",split="train",qc_flag="VALID"))
    t.attrs.update(source_id="separate original B network",source_role="measured",crs="EPSG:4326",
                   time_basis="UTC",temporal_semantics="instantaneous")
    return t


def readback(z):
    with xr.open_dataset(BytesIO(artifact(z,"live-native-forest-continuation.nc",V)[0][1])) as out:
        np.testing.assert_array_equal(out.time,z.time)
        np.testing.assert_array_equal(out[V],z[V])


@pytest.mark.parametrize("kind",["residual","gp"])
def test_live_forest_predictions_and_independent_B_measurements_both_change_output(kind):
    c,d,first,f,g=rf()
    s=measured(d)
    if kind=="residual":
        a=RFA
        b=("B","fusion.residual",[a[0],"source:1"],{})
        def ctx(c,t):
            ds=checked_observation_parent(table_dataset(t,crs="EPSG:4326").assign_attrs(t.attrs),field_metadata={})
            return replace(c,sources=(c.sources[0],EcoDataBundle(ds)))
    else:
        a=("A","fusion.station_rf_joint",["source:0"],{})
        b=("B","fusion.gp_residual",[a[0]],dict(gp_length_scale_m=18000.,gp_signal_std=.81,gp_noise_std=.15))
        c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":list(f.data_vars)}})
        def ctx(c,t):
            return replace(c,parameters={**c.parameters,"gp_independent_station_observations":t})
    z=run(ctx(c,s),graph(a,b)).data.dataset
    m=first.copy(deep=True);m.loc[6:10,"value"]+=.91
    h=s.copy(deep=True);h.loc[5:9,"value"]+=.72
    assert float(abs(z[V]-run(ctx(replace(c,observations=m),s),graph(a,b)).data.dataset[V]).max())>.015
    assert float(abs(z[V]-run(ctx(c,h),graph(a,b)).data.dataset[V]).max())>.025
    with pytest.raises(ValueError,match="exact UTC|exact independent"):
        run(ctx(c,s.assign(time=s.time+pd.Timedelta(minutes=17))),graph(a,b))
    s.loc[0,"station_id"]=first.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(ctx(c,s),graph(a,b))
    readback(z)


def test_live_weather_forest_becomes_new_ordinary_centres_not_new_observations():
    c,d,o,_,g=rf()
    q=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    b=("B","raster_task.station.pykrige_ordinary",[RFA[0]],{})
    output=run(q,graph(RFA,b));z=output.data.dataset
    assert backend_report(output,RFA[1])["kept_RF_native_before_raster_ordinary"]
    assert backend_report(output,b[1])["boundary_extended_pixels"]==0
    native=run(c,graph(RFA)).data
    y=run(replace(q,sources=(native,),observations=None,auxiliaries=()),graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(z[V],y[V],atol=1e-9,rtol=0)
    m=o.copy(deep=True);m.loc[6:10,"value"]+=.91
    assert float(abs(z[V]-run(replace(q,observations=m),graph(RFA,b)).data.dataset[V]).max())>.025
    readback(z)


def test_live_joint_complete_all_real_centres_no_cubic_recovery_needed():
    c,_,_,f,_=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":list(f.data_vars)}})
    a=("A","fusion.station_rf_joint",["source:0"],{})
    b=("B","reconstruction.grid_gap_cubic",["A"],{"grid_gap_recovery":True,"grid_gap_interior_only":True})
    prior=run(c,graph(a)).data.dataset
    with pytest.raises(ValueError) as exc:
        run(c,graph(a,b))
    rec=failure_feedback(exc.value)["no_operation"]
    assert rec["executed"] is False and rec["kept_values"]==prior[V].size
    readback(prior)
