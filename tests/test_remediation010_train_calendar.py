"""Cressman preserves actual hours; CalendarKNN predicts only from untouched earlier gauge."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import native_cressman_calendar as sc
from ecodata.algorithms.station_series import station_target_from_dataset
from test_remediation009_train_metpy import V,YS,ctx,execute,input_data,op,reopen


def actual(k):
    d,q,g=input_data(k,n=48)
    t=pd.date_range("2024-07-19T10" if not k else "2024-08-03T21",periods=48,freq="h")
    d=d.assign_coords(time=t)
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    d[V].attrs["physical_definition"]="true instantaneous near-surface air temperature at the verified UTC"
    q.time=np.repeat(t.values,len(YS))
    empty=[11,30+k]
    q=q.loc[~q.time.isin(t.values[empty])].copy()
    prior_t=pd.date_range("2023-07-01T00" if not k else "2023-08-01T00",periods=24*31,freq="h")
    idx=np.arange(len(prior_t))
    value=284.5+.018*idx/24+2.89*np.cos((idx%24)*np.pi/12+.28)+.5*np.sin(idx*.108)
    attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="distinct earlier true local gauge file",
               entity_id="surveyed-withheld-target-site",source_role="measured",ecodata_resource_provenance="measured",
               split="train",ecodata_resource_role="training_reference",ecodata_resource_for=d.attrs["source_id"],
               ecodata_resource_variable=V)
    meta={**d[V].attrs,"spatial_semantics":"point","source_role":"measured"}
    ref=xr.Dataset({V:("time",value,meta)},coords=dict(time=prior_t,lat=float(g.lat.values[1]),lon=float(g.lon.values[1])),
                     attrs=attrs)
    ref.time.attrs.update(timezone="UTC",time_basis="UTC")
    sta=station_target_from_dataset(ref,V)
    return d,q,g,ref,sta,empty


def call(d,q,g,ref,sta):
    c=ctx(d,q,g,prior_resources={"training_reference":ref},allow_training=True,verified_station_target=sta)
    n=[op("A",sc.CRESSMAN),op("station",sc.BRIDGE,"A",series_kind="hourly"),op("B",sc.B,"station")]
    return execute(c,*n)


@pytest.mark.parametrize("k",[0,1])
def test_real_calendar_gap_fill_and_real_cressman_retention_are_not_same_value_dependency(k):
    d,q,g,r,site,missing=actual(k)
    base,trace=call(d,q,g,r,site)
    assert base[V].dims==("time",) and np.isfinite(base[V]).all()
    p=next(x for x in trace if x["operation"]==sc.CRESSMAN)["outputs"]["field"]["metadata"]["report"]
    assert p[sc.RECEIPT]==[str(t) for t in d.time.values[missing]]
    assert trace[-1]["outputs"]["field"]["metadata"]["report"]["filled"]==2
    q2=q.copy();q2.loc[q2.time==d.time.values[14],"value"]+=1.3
    changed,_=call(d,q2,g,r,site)
    delta=changed[V].values-base[V].values
    assert delta[14]==pytest.approx(1.3) and np.count_nonzero(np.abs(delta)>1e-10)==1
    # The actual KNN new values are determined by earlier independent history
    # and timestamps, not by today's Cressman neighbors.
    m=r.copy(deep=True);m[V].values[:]+=.42
    other,_=call(d,q,g,m,site)
    keep=(other[V]-base[V]).values
    np.testing.assert_allclose(keep[missing],.42,rtol=0,atol=1e-11)
    present=np.ones(len(d.time),bool);present[missing]=False
    np.testing.assert_array_equal(keep[present],0)
    reopen(base)
    print(json.dumps(dict(case="10-059",variant=k,A_visible_changes_K=delta[14],
                         A_effect_on_new_B_K=float(np.max(abs(delta[missing]))),
                         B_earlier_independent_K=float(np.max(abs(keep[missing]))),filled=2,
                         prior_hours=r.time.size,app_hours=d.time.size,readback=True)))


@pytest.mark.parametrize("bad,why",[("holder","Protected|protected|train-only"),
                                    ("site","Station locations|same|identical target"),
                                    ("reused","independent|separate"),("overlap","strictly earlier")])
def test_calendar_does_not_guess_only_one_epoch_or_incompatible_zone(bad,why):
    d,q,g,r,site,_=actual(0)
    if bad=="holder":r.attrs["split"]="holdout"
    if bad=="site":site={**site,"lon":site["lon"]+.004}
    if bad=="reused":r.attrs["source_id"]=q.attrs["source_id"]
    if bad=="overlap":
        r=r.assign_coords(time=r.time+np.timedelta64(444,"D"))
        r.time.attrs.update(timezone="UTC",time_basis="UTC")
    with pytest.raises(ValueError,match=why):
        call(d,q,g,r,site)
