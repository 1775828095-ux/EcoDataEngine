"""A live DQM model contributes its true native instant to strict EDK."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.platform_search import platform_registry
from test_batch021_history_output_directions import graph, run
from test_batch027_affine_and_eqm_physical_routes import physical_grid, pair, VAR
from test_raster_pchip_scoped_interval import ctx

DQM="bias.xsdba_dqm"
EDK="fusion.kriging_edk"


def setup():
    app=physical_grid("2025-07-01T08",1,instantaneous=True)
    past=physical_grid("2022-06-14T08",240,instantaneous=True)
    obs=physical_grid("2022-06-14T08",240,instantaneous=True,reference=True)
    t=pd.Timestamp(app.time.values[0])
    n=12
    y=np.linspace(float(app.lat[0])+.018,float(app.lat[-1])-.039,n)
    x=np.roll(np.linspace(float(app.lon[0])+.027,float(app.lon[-1])-.038,n),3)
    d=pd.DataFrame(dict(station_id=[f"independent-current-meteo-station-{i}" for i in range(n)],
        longitude=x,latitude=y,value=280.7+.38*np.arange(n)+.12*np.sin(.74*np.arange(n)),unit="K",
        variable=app[VAR].attrs["physical_variable"],split="train",qc_flag="VALID",source_role="measured",time=t))
    d.attrs.update(source_id="separate-original-current-weather-instruments",source_role="measured",time_basis="UTC",
        temporal_semantics="instantaneous",crs="EPSG:4326")
    c=replace(ctx(app),observations=d,target_lat=tuple(app.lat.values),target_lon=tuple(app.lon.values),
        parameters={**pair(app,past,obs),"observation_crs":"EPSG:4326"})
    a=("DQM",DQM,["source:0"],dict(adjustment_kind="+",nquantiles=10))
    return c,app,d,a


def test_live_dqm_numeric_drift_distinct_measured_epoch_and_guard():
    c,app,cohort,a=setup()
    registry=platform_registry()
    p=registry.get(DQM).run(replace(c,parameters={**c.parameters,**a[3]}))
    plugin=registry.get(EDK)
    b=("EDK",EDK,["DQM"],{})
    full=run(c,graph(a,b)).data.dataset
    epoch=app.time.values[0]
    assert full.time.ndim==0 and full.time.values==epoch
    bound=replace(c,sources=(p.data,))
    direct=plugin.run(bound)
    assert direct.report["parent_numeric_values_used"] and direct.report["actual_verified_dqm_drift"]
    np.testing.assert_allclose(direct.data.dataset[VAR],full[VAR],rtol=0,atol=1e-10)
    partly=app.copy(deep=True);partly[VAR].values[0,-2:,-2:]+=1.38
    moved=run(replace(c,sources=(EcoDataBundle(partly),)),graph(a,b)).data.dataset
    q=cohort.copy(deep=True);q.loc[0,"value"]+=.61
    only_stations=plugin.run(replace(bound,observations=q)).data.dataset
    assert float(abs(moved[VAR]-full[VAR]).max())>.05
    assert float(abs(only_stations[VAR]-full[VAR]).max())>.05
    with xr.open_dataset(BytesIO(artifact(full,"verified-dqm-edk.nc",VAR)[0][1])) as out:
        np.testing.assert_array_equal(out.time,full.time)
        np.testing.assert_array_equal(out[VAR],full[VAR])
    held=q.assign(split="final_test")
    same=q.copy(deep=True);same.attrs["source_id"]=app.attrs["source_id"]
    for invalid,name in ((cohort.assign(time=cohort.time+pd.Timedelta(minutes=8)),"times differ"),
                         (held,"split=train"),(same,"distinct measured source"),(q.assign(unit="mm"),"quantity and unit")):
        result=plugin.compatibility(replace(bound,observations=invalid))
        assert not result.eligible and name in result.reasons[0],result.reasons
    assert not plugin.compatibility(replace(bound,sources=(EcoDataBundle(p.data.dataset),))).eligible
    with pytest.raises(SchemaError,match="archived or substituted"):
        plugin.run(replace(bound,auxiliaries=(p.data.dataset,)))
