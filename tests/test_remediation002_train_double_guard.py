"""Two genuine fully matched histories per directed repeated-bias case."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture, repaired, VAR, SIM
from test_batch021_history_output_directions import graph,netcdf,run

RATIO="bias.prior_series_ratio"
MONTHLY="bias.prior_series_monthly_ratio"
DQM="bias.xsdba_dqm"
QDM="bias.xsdba_qdm"
SCALING="bias.xsdba_scaling"
UNITS="units.harmonize"

CASES=[("02-069",RATIO,SCALING),("02-097",RATIO,DQM),("02-098",MONTHLY,QDM),
       ("02-099",RATIO,QDM),("02-100",QDM,DQM),("03-039",SCALING,DQM)]


def step(key,method,parent,*,explicit=False):
    params={} if method in {RATIO,MONTHLY} else dict(nquantiles=10,adjustment_kind="+")
    if explicit:
        params["replay_training_prefix"]=True
    return key,method,[parent],params


@pytest.fixture(scope="module",params=[0,1])
def conditions(request):
    variant=request.param
    app,hist,obs,held=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    hist=hist.assign({VAR:repaired(hist)})
    if variant:
        # Different earlier year pair and genuinely different complete
        # method responses, still one verified same-support gauge.
        for d in (hist,obs):
            clock=d.time.values.copy()-np.timedelta64(365,"D")
            bounds=d.time_bounds.values.copy()-np.timedelta64(365,"D")
            d["time_bounds"].values[:]=bounds
            d.coords["time"]=xr.DataArray(clock,dims="time",attrs=dict(d.time.attrs))
        obs[VAR].values[:,0,0]+=.32*np.cos(np.arange(len(obs.time))*.12)+.42
        hist[VAR].values[:,0,0]+=.27*np.sin(np.arange(len(hist.time))*.26)
        app[VAR].values[:,0,0]+=.39*np.cos(np.arange(len(app.time))*.17)
    assert not (set(hist.time.values)&set(held.time.values)) and hist.time_bounds.values[-1,1] < app.time.values[0]
    assert np.array_equal(hist.time_bounds,obs.time_bounds)
    x,y=hist[VAR],obs[VAR]
    ratio=float(y.sum()/x.sum())
    monthly=(y.groupby("time.month").sum()/x.groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    assert np.array_equal(monthly.month,np.arange(1,13))
    metadata=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1]),unit=x.attrs["units"])
    fitted={RATIO:xr.Dataset(dict(mean_ratio=xr.DataArray(ratio)),attrs=metadata),
            MONTHLY:xr.Dataset(dict(monthly_ratio=monthly),attrs=metadata)}
    prior=dict(historical_simulation=x.assign_attrs(split="train"),
               training_reference=y.assign_attrs(split="train"),calibration_source_id=SIM)
    ctx=replace(daily_scaling_context(app,hist,obs),model_constraints={})
    products={}
    for m in (RATIO,MONTHLY,DQM,QDM,SCALING):
        p={"fitted_state":fitted[m]} if m in fitted else prior
        product=run(replace(ctx,parameters=p),graph(step("single",m,"source:0"))).data.dataset
        assert np.isfinite(product[VAR]).all() and float(abs(product[VAR]-app[VAR]).max())>.2
        netcdf(product,VAR)
        products[m]=product
    return variant,ctx,app,hist,prior,fitted,products


@pytest.mark.parametrize("ident,a,b",CASES)
def test_independent_same_source_distributions_both_work_but_serial_guard(ident,a,b,conditions):
    variant,ctx,app,hist,prior,fitted,products=conditions
    p={**prior,**({"fitted_state":fitted[a]} if a in fitted else {})}
    joined=graph(step("A",a,"source:0"),step("B",b,"A",explicit=True))
    with pytest.raises(ValueError,match="second bias correction"):
        run(replace(ctx,parameters=p),joined)
    bridge=("convert",UNITS,["A"],dict(target_unit="cm/day"))
    mixed=run(replace(ctx,parameters=p),graph(step("A",a,"source:0"),bridge)).data.dataset
    np.testing.assert_allclose(mixed[VAR].values,.1*products[a][VAR].values,atol=1e-12,rtol=0)
    with pytest.raises(ValueError,match="second bias correction"):
        run(replace(ctx,parameters=p),graph(step("A",a,"source:0"),bridge,step("B",b,"convert")))
    opened_bytes=artifact(mixed,"cycle002-detached-prior-correction.nc",VAR)[0][1]
    with xr.open_dataset(BytesIO(opened_bytes)) as reopened:
        detached=reopened.load()
    with pytest.raises(Exception,match="second bias correction"):
        run(replace(ctx,sources=(EcoDataBundle(detached),),parameters=prior),graph(step("B",b,"source:0")))
    print(json.dumps(dict(id=ident,variant=variant,prior_pairs=len(hist.time),later_days=len(app.time),
         A_standalone=float(abs(products[a][VAR]-app[VAR]).max()),B_standalone=float(abs(products[b][VAR]-app[VAR]).max()),
         serial_blocked=True,valid_unit_bridge_does_not_erase_prior_correction=True,detached_also_blocked=True,netcdf=True)))
