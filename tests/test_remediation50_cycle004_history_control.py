"""Executable alternatives, repeat correction guard, and exact native raster cubic."""
from dataclasses import replace
from io import BytesIO
import hashlib,json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,repaired,VAR,SIM
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle003_spatial_affine import collect_numeric,case,execute,node

QDM="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
SCALING="bias.xsdba_scaling"
DYNAMIC="bias.dynamic_regime"
CUBIC="raster_task.spatial.xarray_cubic"
AFFINE="bias.station_affine"


def step(name,method,parent):
    options={} if method in {DYNAMIC,SCALING} else dict(nquantiles=12,adjustment_kind="+")
    return name,method,[parent],options


def histories(alt,multi):
    app,old,gauge,hold=dqm_fixture()
    app=app.assign({VAR:repaired(app)});old=old.assign({VAR:repaired(old)})
    shift=np.timedelta64(367,"D") if alt else np.timedelta64(0,"D")
    for d in (old,gauge):
        t=d.time.copy(deep=True);d.time_bounds.values[:]-=shift;d.coords["time"]=t-shift
        d.time.attrs.update(t.attrs)
    if alt:
        gauge[VAR].values[:,0,0]+=.27+.21*np.cos(np.arange(gauge.sizes["time"])*.32)
        old[VAR].values[:,0,0]+=.26*np.sin(np.arange(old.sizes["time"])*.25)
        app[VAR].values[:,0,0]-=.35+.12*np.sin(np.arange(app.sizes["time"])*.37)
    assert old.time_bounds.values[-1,1]<app.time_bounds.values[0,0] and np.array_equal(old.time_bounds,gauge.time_bounds)
    stations=None
    if multi:
        y=27.+.3*np.arange(6);x=115.+.3*np.arange(7)
        def wide(d,k):
            s=d.isel(lat=0,lon=0,drop=True).expand_dims(lat=y,lon=x)
            f=s[VAR].transpose("time","lat","lon")
            p=np.arange(len(d.time))[:,None,None];i=np.arange(len(y))[None,:,None];j=np.arange(len(x))[None,None,:]
            values=f.values+.33*i+.96*j+.22*np.sin(p*.3+i*.5+(k+1)*j*.25)+.09*i*j
            s[VAR]=f.copy(data=values)
            s["time_bounds"]=d.time_bounds
            return s
        app,old,gauge=[wide(d,k) for k,d in enumerate((app,old,gauge))]
        rng=np.random.default_rng(350+alt)
        la=rng.uniform(y[0]+.01,y[-1]-.01,54);lo=rng.uniform(x[0]+.01,x[-1]-.01,54)
        vals=float(app[VAR].mean())+.51*(la-y[0])+1.2*(lo-x[0])+1.9+.115*np.sin(np.arange(len(la)))
        stations=pd.DataFrame(dict(station_id=[f"distinct-D-site-{i}" for i in range(len(la))],
            latitude=la,longitude=lo,value=vals,unit="mm/day",split="train",qc_flag="VALID",
            variable="precipitation_amount"))
        stations.attrs.update(source_id="actual-independent-regime-calibration-station-network",
                              source_role="measured",crs="EPSG:4326")
    original_clock=hold.time.values.copy(); initial=hashlib.sha256(hold[VAR].values.tobytes()).hexdigest()
    ctx=replace(daily_scaling_context(app,old,gauge),model_constraints={},observations=stations,
         target_lat=tuple(app.lat.values),target_lon=tuple(app.lon.values))
    resources=dict(historical_simulation=old[VAR].assign_attrs(split="train"),
                   training_reference=gauge[VAR].assign_attrs(split="train"),calibration_source_id=SIM)
    return replace(ctx,parameters=resources),app,old,hold,original_clock,initial


@pytest.mark.parametrize("ident,a,b",[
    ("04-044",QDM,SCALING),("04-059",SCALING,EQM),("04-064",QDM,DYNAMIC),
])
@pytest.mark.parametrize("alt",[False,True])
def test_methods_work_as_alternatives_and_guard_current_and_persisted_products(ident,a,b,alt):
    c,raw,old,h,clock,digest=histories(alt,b==DYNAMIC)
    first=run(c,graph(step("A",a,"source:0"))).data.dataset
    alternate=run(c,graph(step("B",b,"source:0"))).data.dataset
    sa=float(abs(first[VAR]-raw[VAR]).max());sb=float(abs(alternate[VAR]-raw[VAR]).max())
    assert min(sa,sb)>.15
    netcdf(first,VAR);netcdf(alternate,VAR)
    joined=graph(step("A",a,"source:0"),step("B",b,"A"))
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,joined)
    bridge=("U","units.harmonize",["A"],dict(target_unit="cm/day"))
    converted=run(c,graph(step("A",a,"source:0"),bridge)).data.dataset
    np.testing.assert_allclose(converted[VAR],.1*first[VAR],atol=1.e-10,rtol=0)
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(step("A",a,"source:0"),bridge,step("B",b,"U")))
    with xr.open_dataset(BytesIO(artifact(first,"actual-calibration-NOT-an-original-input.nc",VAR)[0][1])) as f:
        with pytest.raises(ValueError,match="second bias correction"):
            run(replace(c,sources=(EcoDataBundle(f.load()),)),graph(step("B",b,"source:0")))
    np.testing.assert_array_equal(clock,h.time)
    assert digest==hashlib.sha256(h[VAR].values.tobytes()).hexdigest()
    print(json.dumps(dict(original_id=ident,alt=alt,A_standalone=sa,B_standalone=sb,prior_days=len(old.time),NC=True,
        exact_pair_rejected=True,neutral_bridge_does_not_erase_calibration=True,detached_rejected=True,holdout_untouched=True)))


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize("mode",["scalar","singleton"])
def test_current_registered_raster_cubic_reaches_affine_at_real_same_utc(alt,mode):
    values=collect_numeric(CUBIC,alt=alt,mode=mode)
    print(json.dumps(dict(original_id="04-045",**values)))


@pytest.mark.parametrize("fault,expected",[
    ("wrong-hour","times differ|same"),("interval","instant|interval|time"),
    ("two-times","verify|single|date|time"),("reused","independent|distinct"),
])
def test_registered_raster_cubic_preserves_roles_and_does_not_guess_epoch(fault,expected):
    c,*_=case(CUBIC,mode="two-times" if fault=="two-times" else "singleton",fault=fault)
    with pytest.raises(ValueError,match=f"(?i){expected}"):
        execute(c,node("A",CUBIC),node("B",AFFINE,"A"))
