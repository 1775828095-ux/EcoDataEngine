"""The actual modeled spike recipe must be applied to earlier data before fitting the ratio."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import verify
from ecodata.desktop.field_workflows import execute as desktop_execute
from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources

V = "rain"
A = "quality.robust_spike_mask"
B = "bias.prior_series_ratio"
MODEL = "known-physics-site-model"
GAUGE = "independent-native-gauge"

def station(values,start,id,role,split):
    t=pd.date_range(start,periods=len(values),freq="D")
    v=xr.Dataset({V:(("time",),values,dict(units="mm",spatial_semantics="point",time_basis="UTC",
           physical_variable="precipitation_amount",temporal_semantics="interval_total",
           physical_definition="Rainwater depth per true native UTC day at surveyed location",data_kind="continuous",source_role=role)),
           "time_bounds":(("time","bounds"),np.c_[t.values,(t+pd.Timedelta(days=1)).values])},
          coords=dict(time=t,lat=30.31,lon=110.24),
          attrs=dict(crs="EPSG:4326",source_id=id,station_id="survey-01",entity_id="survey-01",source_role=role,time_basis="UTC",split=split))
    v.lat.attrs.update(units="degrees_north",standard_name="latitude")
    v.lon.attrs.update(units="degrees_east",standard_name="longitude")
    v.time.attrs.update(timezone="UTC",bounds="time_bounds")
    v.time.encoding["units"]=v.time_bounds.encoding["units"]="days since 2000-01-01"
    return v

def design():
    rng=np.arange(96,dtype=float);tick=np.arange(60,dtype=float)
    a=3.14+.53*np.sin(.42*tick)+.43*np.cos(.31*tick)+.013*tick; a[17]=146.
    q=3.16+.72*np.sin(.31*rng)+.39*np.cos(.17*rng)+.011*rng; q[37]=196.
    w=4.00+.57*np.sin(.31*rng+.08)+.46*np.cos(.17*rng)+.014*rng
    raw=station(a,"2025-07-01",MODEL,"model_estimate","application")
    old=station(q,"2023-07-01",MODEL,"model_estimate","train")
    old.attrs.update(ecodata_resource_role="historical_simulation",ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    obs=station(w,"2023-07-01",GAUGE,"measured","train")
    obs.attrs.update(ecodata_resource_role="training_reference",ecodata_resource_for=MODEL,ecodata_resource_variable=V,ecodata_resource_provenance="measured")
    return raw,old,obs

def graph(source="source:0", mode="median"):
    return dict(nodes=[dict(id="a",algorithm=A,parents=[source],parameters={"k_sigma":6.,"clip_mode":mode}),
                       dict(id="b",algorithm=B,parents=["a"],parameters={})],output="b")

def run(c, g):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)

def expected(raw,old,obs):
    h=old[V].values.copy();h[37]=np.median(h)
    a=raw[V].values.copy();a[17]=np.median(a)
    return a*float(obs[V].values.sum()/h.sum())

def test_automatic_same_executed_recipe_without_a_manual_flag():
    raw,old,obs=design(); p={"historical_simulation":old,"training_reference":obs}
    measured_before=obs.copy(deep=True)
    raw["uncertainty"] = xr.full_like(raw[V],.22).assign_attrs(units="mm",uncertainty_kind="standard_deviation",uncertainty_for_variable=V)
    raw[V].attrs["uncertainty_variable"]="uncertainty"
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",parameters={"prior_resources":p},model_constraints={"unit":"mm","nonnegative":True})
    result=run(c,graph());out=result.data.dataset
    np.testing.assert_allclose(out[V],expected(raw,old,obs),rtol=0,atol=1e-12)
    assert "uncertainty" not in out and "uncertainty_variable" not in out[V].attrs
    with xr.open_dataset(BytesIO(out.to_netcdf())) as d:
        np.testing.assert_array_equal(out[V],d[V]);np.testing.assert_array_equal(raw.time_bounds,d.time_bounds)
    same=obs.assign_attrs(source_id=MODEL)
    with pytest.raises(ValueError,match="independent source_id"):
        run(replace(c,parameters={"prior_resources":dict(p,training_reference=same)}),graph())
    held=obs.assign_attrs(split="holdout")
    with pytest.raises(ValueError,match="exclusively split=train"):
        run(replace(c,parameters={"prior_resources":dict(p,training_reference=held)}),graph())
    wrong=old.copy(deep=True);wrong[V].values[37]=np.median(wrong[V])
    with pytest.raises(ValueError,match="actually replace only"):
        run(replace(c,parameters={"prior_resources":dict(p,historical_simulation=wrong)}),graph())
    stale=xr.Dataset({"mean_ratio":xr.DataArray(float(obs[V].sum()/old[V].sum()))},
         attrs=dict(calibration_source_id=MODEL,unit="mm",training_end=str(old.time.values[-1])))
    with pytest.raises(ValueError,match="separate declared"):
        run(replace(c,parameters={"fitted_state":stale}),graph())
    with pytest.raises(ValueError,match="pre-fitted state .* cannot substitute independent prior replay"):
        run(replace(c,parameters={**c.parameters,"fitted_state":stale}),graph())
    cannot_skip=graph()
    cannot_skip["nodes"][-1]["parameters"]["replay_training_prefix"]=False
    with pytest.raises(ValueError,match="cannot skip its required same-prefix earlier replay"):
        run(c,cannot_skip)
    with pytest.raises(ValueError,match="actual reviewed same-prefix"):
        run(replace(c,parameters={"fitted_state":stale}),graph(mode="nan"))
    xr.testing.assert_identical(obs,measured_before)


@pytest.mark.parametrize("consumer,spike,indirect",[
    ("bias.xsdba_scaling", {"clip_mode":"median","k_sigma":6.}, False),
    ("bias.xsdba_qdm", {"clip_mode":"median","k_sigma":6.}, False),
    ("bias.xsdba_extreme", {"clip_mode":"median","k_sigma":6.}, False),
    (B, {"clip_mode":"nan"}, False),
    (B, {"clip_mode":"median","k_sigma":7.}, False),
    (B, {"clip_mode":"median","k_sigma":6.}, True),
])
def test_other_mad_recipes_never_auto_bind_prior(consumer,spike,indirect):
    from ecodata.desktop.workflow_auto_ports import complete

    proposed=graph()
    proposed["nodes"][0]["parameters"]=spike
    proposed["nodes"][-1]["algorithm"]=consumer
    if indirect:
        proposed["nodes"].insert(1,dict(id="between",algorithm="units.harmonize",
               parents=["a"],parameters={"target_unit":"mm"}))
        proposed["nodes"][-1]["parents"]=["between"]
    with pytest.raises(ValueError,match="未验证可重放"):
        complete(proposed,[{"id":"source:0"}],
                 {"training_reference":"D2.F1","historical_simulation":"D3.F1"})


def test_misdeclared_mad_does_not_compile_as_a_generic_registered_prefix():
    raw,old,obs=design()
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",
          parameters={"prior_resources":{"historical_simulation":old,"training_reference":obs}})
    bad=graph(mode="nan")
    bad["nodes"][-1]["parameters"]["replay_training_prefix"]=True
    with pytest.raises(ValueError,match="deterministic single-source"):
        run(c,bad)


@pytest.mark.parametrize("bridge",["units.harmonize","bridge.select_time"])
def test_ordinary_guard_cannot_be_bypassed_via_registered_legacy_state(bridge):
    raw,old,obs=design()
    stale=xr.Dataset({"mean_ratio":xr.DataArray(float(obs[V].sum()/old[V].sum()))},
        attrs=dict(calibration_source_id=MODEL,unit="mm",training_end=str(old.time.values[-1])))
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",
        parameters={"fitted_state":stale},model_constraints={"unit":"mm","nonnegative":True})
    proposed=graph()
    parameters={"target_unit":"mm"} if bridge=="units.harmonize" else {"timestamps":list(map(str,raw.time.values))}
    proposed["nodes"].insert(1,dict(id="bridge",algorithm=bridge,parents=["a"],parameters=parameters))
    proposed["nodes"][-1]["parents"]=["bridge"]
    # Unit conversion is still an unsupported multi-step prefix. Exact
    # direct UTC selection is now supported on an original model with its
    # own earlier inputs, so this indirect legacy-state attempt must fail
    # one step earlier via the dedicated original-source/old-state guard.
    reason = ("deterministic single-source" if bridge == "units.harmonize" else
              "Selected station ratio requires a live exact UTC selector on one original model, not stale state")
    with pytest.raises(ValueError,match=reason):
        run(c,proposed)


def test_ordinary_scanner_discovers_two_actual_earlier_inputs(tmp_path):
    raw,old,obs=design()
    for name,ds in (("application",raw),("model-training-only",old),("gauge-training-only",obs)):
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids={row["name"]: next(f"D{i}.F{j}" for j,field in enumerate(row["fields"],1) if field["name"]==V)
         for i,row in enumerate(scan["rows"],1)}
    checked={v:dict(variable_name=V) for v in ids.values()}
    proto=make_field_workflow_protocol(scan,{"fields":[ids["application.nc"]]}, {"target_unit":"mm"},checked)
    include_training_resources(scan,proto,checked)
    spec=field_workflow_option(dict(graph=graph(ids["application.nc"])),dict(id="exact-same-MAD-ratio",field_workflow_protocol=proto))
    verify(scan,[spec])
    assert spec["field_trial_passed"],[d.get("failure",{}).get("reason") for d in spec["field_trials"]]
    frozen=next(record["public_executed_graph"] for record in spec["field_trials"] if record["status"]=="PASS")
    f,_,report=desktop_execute(scan,spec,full=True,frozen_graph=frozen)
    assert report["public_executed_graph"]==frozen
    with xr.open_dataset(BytesIO(f[1])) as out:
        np.testing.assert_allclose(out[V],expected(raw,old,obs),rtol=0,atol=1e-12)
        np.testing.assert_array_equal(out.time_bounds,raw.time_bounds)
