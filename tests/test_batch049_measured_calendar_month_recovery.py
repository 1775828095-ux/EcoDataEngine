"""Complete independently measured history attests a live monthly-climatology edge."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.resource_preparation import prepare
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import model, node, run, V

A = "reconstruction.daily_month_mean"
B = "temporal.semantic"


def inputs(delta=0.):
    app, context = model()
    clock = pd.date_range('2023-01-01', '2023-12-31')
    ref = xr.Dataset({V: (('time','lat','lon'), (1+clock.month.values*.23)[:,None,None],
                         dict(app[V].attrs,source_role='measured',split='train')),
       'time_bounds': (('time','bounds'), np.c_[clock.values,(clock+pd.Timedelta(days=1)).values])},
       coords=dict(time=clock,lat=app.lat,lon=app.lon),attrs=dict(app.attrs,source_id='independent-earlier-calendar-gauge',
            split='train',source_role='measured',ecodata_resource_role='training_reference',
            ecodata_resource_for=app.attrs['source_id'],ecodata_resource_variable=V))
    ref[V].values[clock.month==2]+=delta
    ref.time.attrs.update(bounds='time_bounds',time_basis='UTC')
    ref.time.encoding["units"]=ref.time_bounds.encoding["units"]="days since 2023-01-01"
    pre=replace(context,parameters={**context.parameters,'allow_training':True,
         'prior_resources':{'training_reference':ref}},model_constraints={'output_unit':'mm'})
    ready=prepare(pre,{'training_reference':ref},None,{},input_variable=V)
    assert ready.parameters['fitted_state'].month_mean.size==12
    return app,ref,ready


def nodes(frequency="1MS"):
    return node('a',A,'source:0'),node('b',B,'a',target_time_frequency=frequency)


def test_actual_earlier_measured_calendar_fill_contributes_to_bounded_month():
    app,r,c=inputs();_,_,alt=inputs(.31)
    a,b=nodes()
    dd=run(c,a,b);qq=run(alt,a,b)
    assert dd[V].attrs['units']=='mm' and dd[V].attrs['source_role']=='model_estimate'
    assert dd.daily_month_mean_estimated_day_count.item()==1
    assert dd.daily_month_mean_retained_day_count.item()==28
    assert qq[V].item()-dd[V].item()==pytest.approx(.31)
    with xr.open_dataset(BytesIO(dd.to_netcdf())) as reopen:
        np.testing.assert_array_equal(reopen[V],dd[V])
        np.testing.assert_array_equal(reopen.time_bounds.values,
            np.array([["2024-02-01","2024-03-01"]],dtype="datetime64[ns]"))
        np.testing.assert_array_equal(reopen.daily_month_mean_filled_utc_day.values,
             app.time.values[np.flatnonzero(app[V].isnull().values.ravel())])


@pytest.mark.parametrize("fault",["held","no-reference","stale-state","short-year","other-station","fake-ref-role"])
def test_calendar_successor_denies_unproven_history_without_changing_legacy_recovery(fault):
    _,ref,cur=inputs()
    p=dict(cur.parameters);a,b=nodes()
    if fault=="held":ref=ref.assign_attrs(split='holdout')
    elif fault=="short-year":ref=ref.isel(time=slice(1,None))
    elif fault=="other-station":ref=ref.assign_coords(lat=(ref.lat.dims,ref.lat.values+.04))
    elif fault=="fake-ref-role":ref=ref.assign_attrs(source_role='model_estimate')
    elif fault=="stale-state":
        stale=p['fitted_state'].copy(deep=True);stale.month_mean.values[1]+=.1;p['fitted_state']=stale
    p['prior_resources']={} if fault=='no-reference' else {'training_reference':ref}
    bad=replace(cur,parameters=p)
    assert np.isfinite(run(replace(bad,model_constraints={}),a)[V]).all()
    with pytest.raises(DAGError,match="complete earlier independent measured calendar"):
        run(bad,a,b)


def test_only_complete_original_calendar_bins_not_partial_or_hourly():
    d,_,c=inputs();a,b=nodes()
    incomplete=replace(c,sources=(EcoDataBundle(d.isel(time=slice(1,None))),))
    with pytest.raises(DAGError,match="complete original bounded UTC calendar months"):
        run(incomplete,a,b)
    with pytest.raises(DAGError,match="only verified for complete UTC calendar months"):
        run(c,a,nodes('1h')[1])
    with pytest.raises(DAGError,match="calendar-month depth in mm"):
        run(replace(c,model_constraints={'output_unit':'mm/day'}),a,b)
