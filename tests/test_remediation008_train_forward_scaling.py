"""Single-site UTC daily forward recovery, sensitive fit and truthful dry-window provenance."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle007_series import extreme_fixture
from test_remediation50_cycle003_series import station_desktop,reopen_desktop
from test_remediation003_train_temporal import shift_time

B="bias.xsdba_scaling"

def get(k,*,proof=True):
    c,app,h,g,v,a,_=extreme_fixture(bool(k))
    return c,app,h,g,v,a,("B",B,[a[0]],{"replay_training_prefix":True} if proof else {})

def prepare(c,d,h,g):
    return replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,"prior_resources":dict(historical_simulation=h,training_reference=g)})

def previous(values):
    q=values.copy()
    holes=np.flatnonzero(np.isnan(q))
    assert len(holes)>0
    q[holes]=q[holes-1]
    return q

@pytest.mark.parametrize("k",[0,1])
def test_actual_native_forward_values_and_independent_mean(k):
    c,d,h,g,v,a,b=get(k)
    p=run(c,graph(a)).data.dataset
    result=run(c,graph(a,b));out=result.data.dataset
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[a[1]] and proof["training_records"]==len(g.time)
    assert proof["observed_source_id"]!=proof["historical_source_id"] and not proof["used_application_values_for_fitting"]
    np.testing.assert_allclose(p[v],previous(d[v].values),rtol=0,atol=1e-10)
    np.testing.assert_allclose(out[v],previous(d[v].values)+(g[v].values-previous(h[v].values)).mean(),rtol=0,atol=1e-10)
    holes=np.flatnonzero(np.isnan(d[v].values))
    change=d.copy(deep=True);change[v].values[holes[0]-1]+=.51
    mp=g.copy(deep=True);mp[v].values[:]+=.47
    ra=run(prepare(c,change,h,g),graph(a,b)).data.dataset
    rb=run(prepare(c,d,h,mp),graph(a,b)).data.dataset
    ea=float(abs(ra[v]-out[v]).isel(time=holes[0]));eb=float(abs(rb[v]-out[v]).max())
    assert ea==pytest.approx(.51,abs=1e-9) and eb==pytest.approx(.47,abs=1e-9)
    file,_=artifact(out,"same-native-daily-forward-read-back.nc",v)
    with xr.open_dataset(BytesIO(file[1])) as encoded:
        np.testing.assert_array_equal(encoded[v],out[v])
        np.testing.assert_array_equal(encoded.time_bounds,p.time_bounds)
        assert encoded[v].attrs["units"]=="mm/day" and encoded[v].attrs["temporal_semantics"]=="accumulation"
        assert float(encoded.lat)==float(d.lat) and float(encoded.lon)==float(d.lon)
        np.testing.assert_array_equal(encoded[v+"__recovered"],p[v+"__recovered"])
    print(json.dumps(dict(case="08-076",variant=k,A_on_filled_day_mm_per_day=ea,B_gauge_mm_per_day=eb,
        measured_unmodified=True,earlier_pairs=len(h.time),application_days=len(d.time),fills=len(holes),readback=True)))

@pytest.mark.parametrize("fault,reason",[
    ("holdout","train|protected"),("id","application source_id"),
    ("lat","support coordinates"),("clock","identical actual training times|UTC"),
    ("saved","actual same-prefix earlier replay")])
def test_prior_application_scopes_and_saved_authorization(fault,reason):
    c,d,h,g,v,a,b=get(0)
    if fault=="holdout":g.attrs["split"]="holdout"
    if fault=="id":h.attrs["source_id"]="unrelated earlier model"
    if fault=="lat":g=g.assign_coords(lat=g.lat+.01)
    if fault=="clock":g=shift_time(g,np.timedelta64(1,"D"))
    if fault=="saved":
        one=run(c,graph(a)).data.dataset
        file,_=artifact(one,"detached-forward-prefix.nc",v)
        with xr.open_dataset(BytesIO(file[1])) as z:detached=z.load()
        x=replace(c,sources=(EcoDataBundle(detached),),parameters=dict(training_reference=g[v].assign_attrs(split="train"),
                  historical_simulation=h[v].copy(data=previous(h[v].values)).assign_attrs(split="train"),
                  calibration_source_id=d.attrs["source_id"]))
        with pytest.raises(ValueError,match=reason):
            run(x,graph(("B",B,["source:0"],{})))
    else:
        with pytest.raises(ValueError,match=reason):
            run(prepare(c,d,h,g),graph(a,b))

def test_ordinary_given_graph_scans_same_earlier_history(tmp_path):
    c,d,h,m,v,a,b=get(1,proof=False)
    files=[("a-application.nc",d,v),("b-earlier-model.nc",h,v),("c-earlier-independent-gauge.nc",m,v)]
    sc,row=station_desktop(tmp_path/"forward",files,(a[0],a[1],[files[0][0]],{}),b,selected=[files[0][0]])
    q,rep=reopen_desktop(sc,row)
    expected=run(c,graph(a,("B",B,[a[0]],{"replay_training_prefix":True}))).data.dataset
    np.testing.assert_allclose(q[v],expected[v],atol=1e-9,rtol=0)
    assert rep["formal_acceptance"]["score"]["status"]=="not_scored" and rep["output_read_back"]
    print(json.dumps(dict(case="08-076",desktop_autopair=True,readback=True,
        locked_days=rep["formal_acceptance"]["lock"]["days"],formal_accuracy_not_scored=True)))
