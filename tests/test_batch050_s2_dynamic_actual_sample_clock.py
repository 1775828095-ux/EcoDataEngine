"""A real matched UTC sample mean must not borrow a duplicate day of labels."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch050_s2_optical_prior_qdm_dqm import context as earlier,P,V,CLOCK

OP="bias.dynamic_regime"


def inputs():
    c,native,_,_=earlier()
    t=pd.date_range("2025-09-12T17:12",periods=5,freq="h")
    ds=native.isel(time=slice(0,len(t))).assign_coords(time=t)
    ds.time.attrs.update(CLOCK)
    y=np.linspace(float(ds.lat.min())+.00003,float(ds.lat.max())-.00003,6)
    x=np.linspace(float(ds.lon.min())+.00003,float(ds.lon.max())-.00003,6)
    yy,xx=np.meshgrid(y,x,indexing="ij")
    mean=ds[V].mean("time").interp(lat=xr.DataArray(yy.ravel(),dims="p"),lon=xr.DataArray(xx.ravel(),dims="p"))
    vals=.91*mean.values+.054+.023*np.sin(.49*np.arange(mean.size))
    q=pd.DataFrame(dict(station_id=[f"ground blue-band instrument-{i}" for i in range(mean.size)],
        time=t[0],period_start=t[0],period_end=t[-1],contributing_sample_count=len(t),
        latitude=yy.ravel(),longitude=xx.ravel(),value=vals,split="train",qc_flag="VALID",unit="1",variable=P))
    q.attrs.update(CLOCK,source_id="original independent ground blue-band reflectometer cohort",source_role="measured",
        crs="EPSG:4326",calibration_scope="development_only",temporal_semantics="sample_mean_at_declared_utc_instants",
        sample_times_utc=[str(j) for j in t.values])
    return replace(c,sources=(EcoDataBundle(ds),),observations=q,parameters={}),q,t


def test_actual_S2_dynamic_clock_matches_measurements_and_not_an_interval_or_other_day():
    c,o,t=inputs();g=graph(("actual",OP,["source:0"],{}))
    q=run(c,g);z=q.data.dataset
    np.testing.assert_array_equal(z.time,t)
    assert backend_report(q,OP)["verified_same_band_S2_native_sample_UTC"]
    assert z[V].attrs["source_role"]=="model_estimate"
    assert np.all((z[V].values>=0.)&(z[V].values<=1.))
    move=o.copy(deep=True);move.loc[move.latitude>move.latitude.mean(),"value"]+=.07
    q2=run(replace(c,observations=move),g).data.dataset
    assert float(abs(q2[V]-z[V]).max())>.01
    late=o.copy(deep=True)
    for col in ("time","period_start","period_end"):
        late[col]+=pd.Timedelta(days=1)
    late.attrs.update(sample_times_utc=[str(j) for j in t.values+np.timedelta64(1,"D")])
    inconsistent=o.copy(deep=True);inconsistent.loc[0,"period_end"]+=pd.Timedelta(minutes=12)
    continuous=o.copy(deep=True);continuous.attrs["temporal_semantics"]="interval_mean"
    hold=o.copy(deep=True);hold.loc[3,"split"]="acceptance"
    reuse=o.copy(deep=True);reuse.attrs["source_id"]=c.sources[0].dataset.attrs["source_id"]
    for data,match in [(late,"exactly the same actual model UTC"),(inconsistent,"exactly the same actual model UTC"),
        (continuous,"same-band sample means"),(hold,"train-only measured"),(reuse,"independent train-only measured")]:
        with pytest.raises(ValueError,match=match):
            run(replace(c,observations=data),g)
