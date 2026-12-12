"""Only an actual prior forest archive stays fitting-only across exact selection."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch003_forest_skip import scientific_case
from test_batch042_category_fractions_raster_nonnegative_noop import run

V="fvc"; A="reconstruction.prior_grid_forest"; B="scale.semantic_stack"

def setup():
    c,_=scientific_case();d=c.sources[0].dataset.assign_attrs(workflow_field_name=V)
    d.time.attrs.update(timezone="UTC")
    h=c.auxiliaries[0].copy(deep=True)
    h.training_target.attrs["source_role"]="measured"
    h.time.attrs.update(timezone="UTC")
    t=d.time.values[1];j,i=np.indices(d[V].shape[-2:])
    met=xr.Dataset(dict(humidity=(("lat","lon"),31.+.57*j+.31*i+.1*j*i,
        dict(data_kind="continuous",units="%",temporal_semantics="instantaneous"))),
        coords=dict(lat=d.lat,lon=d.lon,time=t),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="different native weather source"))
    met.time.attrs.update(timezone="UTC")
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(met)),auxiliaries=(h,),
              target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values))
    a=dict(id="forest",algorithm=A,parents=["source:0"],parameters=dict(grid_predictor_features=["lai","rain"]))
    p=dict(id="choose",algorithm="bridge.select_time",parents=["forest"],parameters=dict(timestamps=[str(t)]))
    b=dict(id="stack",algorithm=B,parents=["choose","source:1"],parameters={})
    return c,d,h,met,a,p,b

def test_actual_earlier_archive_and_native_recovery_audit_kept_separate_in_B():
    c,d,h,met,a,p,b=setup()
    a0=run(c,a,p).data.dataset
    c=replace(c,variable="feature_stack",model_constraints={"output_unit":"1"})
    z=run(c,a,p,b).data.dataset
    np.testing.assert_array_equal(z[V],a0[V].values[0])
    assert z.time.values==met.time.values and z.feature.values.tolist()==[V,"humidity"]
    np.testing.assert_array_equal(z.prior_grid_forest_recovered,a0.prior_grid_forest_recovered.values[0])
    assert z.prior_grid_forest_recovered.sum().item()==1
    assert all(name not in z for name in ("rain","lai","training_target"))
    edit=h.copy(deep=True);edit.training_target.values[:10,2:7,2:7]+=.13
    q=run(replace(c,auxiliaries=(edit,)),a,p,b).data.dataset
    assert float(abs(q[V]-z[V]).max())>.02
    assert float(abs(q.feature_stack-z.feature_stack).max())>.01
    np.testing.assert_array_equal(q.humidity,z.humidity)
    peer=met.copy(deep=True);peer.humidity.values[2:4,2:4]+=.68
    alt=run(replace(c,sources=(c.sources[0],EcoDataBundle(peer))),a,p,b).data.dataset
    np.testing.assert_array_equal(alt[V],z[V])
    assert float(abs(alt.humidity-z.humidity).max())>.67
    _,payload=artifact(z,"prior-only-forest-native-feature-stack.nc","feature_stack")[0]
    with xr.open_dataset(BytesIO(payload)) as loaded:
        np.testing.assert_array_equal(loaded.feature_stack,z.feature_stack)
        np.testing.assert_array_equal(loaded[V],z[V])
        np.testing.assert_array_equal(loaded.time,met.time)
        np.testing.assert_array_equal(loaded.prior_grid_forest_recovered,z.prior_grid_forest_recovered)

@pytest.mark.parametrize("fault,why",[
    ("wrong-peer-UTC","actual selected UTC"),("same-source","independent same-UTC"),
    ("held-peer","distinct real instantaneous"),("moved-grid","native plane"),
    ("two-dates","selected recovered UTC plane"),("no-current-gap","selected recovered UTC plane"),
    ("archive-with-unrelated-data","exact independent archive"),("held-training","Locked scoring"),
])
def test_only_selected_live_native_recovery_and_independent_peer_do_not_hide_other_inputs(fault,why):
    c,d,h,met,a,p,b=setup()
    if fault=="wrong-peer-UTC":met=met.assign_coords(time=met.time.values+np.timedelta64(1,"h"))
    if fault=="same-source":met=met.assign_attrs(source_id=h.attrs["source_id"])
    if fault=="held-peer":met=met.assign_attrs(split="holdout")
    if fault=="moved-grid":c=replace(c,target_lon=tuple(np.asarray(c.target_lon)+.0002))
    if fault=="two-dates":p["parameters"]["timestamps"].append(str(d.time.values[3]))
    if fault=="no-current-gap":p["parameters"]["timestamps"]=[str(d.time.values[2])]
    if fault=="archive-with-unrelated-data":h=h.assign(ordinary_unrelated_temperature=h.lai+3.)
    if fault=="held-training":h=h.assign_attrs(split="holdout")
    c=replace(c,sources=(c.sources[0],EcoDataBundle(met)),auxiliaries=(h,),variable="feature_stack",model_constraints={"output_unit":"1"})
    with pytest.raises(ValueError,match=why):
        run(c,a,p,b)
