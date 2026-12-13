"""Exact desktop original-modeled rainy spike quarantine -> visibly independent true gauge ratio."""
from contextlib import ExitStack
from io import BytesIO
import numpy as np
import xarray as xr
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_workflow_station_grid_pairs import _write

V='precip';A='quality.robust_spike_mask';B='fusion.station_grid_ratio';SITE='actual-gauge-native-34'
GAPS=[8,21];REG=platform_registry()

def case(folder,move=0.,ref_shift=0.,bad=None,baseline=False):
    folder.mkdir()
    raw=_write(folder,"a-current-model.nc","model","2024-01-01",60,right=True)
    history=_write(folder,"b-original-earlier-model.nc","model","2020-01-01",366,
                   right=True,role="historical_simulation",link="model")
    gauge=_write(folder,"c-measured-gauge.nc","gauge","2024-01-01",60,station=True,holes=tuple(GAPS),
                 station_id=SITE,role="observations",link="model",right=True,factor=1.45)
    ref=_write(folder,"d-earlier-real-gauge.nc","gauge","2020-01-01",366,station=True,station_id=SITE,
               right=True,role="training_reference",link="gauge",factor=1.65+ref_shift)
    for ds in (raw,history):
        ds[V].attrs['spatial_semantics']='grid_estimate'
        ds.attrs['source_role']='simulation'
    raw[V].values[1,1,1]=153.
    raw[V].values[GAPS[0],1,1]+=move
    history[V].values[[40,80,120],1,1]=[196.,240.,213.]
    ref.attrs['ecodata_resource_provenance']='measured'
    if bad=="fake-model":raw.attrs['source_role']='measured'
    if bad=="used-quarantine":raw[V].values[GAPS[0],1,1]=261.
    if bad=="old-clock":history.time_bounds.values[2,1]+=np.timedelta64(1,'h')
    if bad=="held":ref.attrs['split']='final_test'
    raw.to_netcdf(folder/"a-current-model.nc")
    history.to_netcdf(folder/"b-original-earlier-model.nc")
    ref.to_netcdf(folder/"d-earlier-real-gauge.nc")
    sc,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{j}" for j,z in enumerate(r["fields"],1) if z["name"]==V)
         for i,r in enumerate(sc["rows"],1)}
    checked={k:dict(variable_name=V) for k in ids.values()}
    protocol=make_field_workflow_protocol(sc,dict(fields=[ids["a-current-model.nc"],ids["c-measured-gauge.nc"]]),{},checked)
    include_training_resources(sc,protocol,checked)
    ns=[dict(id="spike",algorithm=A,parents=[ids["a-current-model.nc"]],
             parameters=dict(k_sigma=8.5,clip_mode="median" if bad=="imputation" else "nan")),
        dict(id="station",algorithm=B,parents=["spike"],parameters={})]
    r=field_workflow_option(dict(graph=dict(nodes=ns,output="station")),
                            dict(id="original-modeled-rain-quarantine",field_workflow_protocol=protocol))
    if baseline or bad:
        try:
            with ExitStack() as st:
                c,g,_=bind_workflow_inputs(sc,r["field_bindings"],r["graph"],st,full=True,
                    resources=r.get("resource_bindings"),variable=V,registry=REG,task_id=r["task"])
                UnifiedAlgorithmPipeline(REG).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
        except ValueError as error:
            return dict(status="refused",reason=str(error))
        raise AssertionError('Guard was bypassed')
    verify(sc,[r])
    assert r["field_trial_passed"],r["field_trials"]
    result=selected_result(sc,r)
    info,=result['original_report']
    assert info['output_read_back'] and [x['algorithm'] for x in info['executed_graph']['nodes']]==[A,B]
    assert 'formal_acceptance' not in info
    fit=next(x['outputs']['field']['metadata']['report'] for x in info['trace'] if x['operation']==B)
    assert fit['training_pairs']==363 and fit['excluded_nonfinite_training_pairs']==3 and not fit['reference_used']
    proof=fit['historical_replay'];assert proof['operations']==[A] and not proof['application_labels_used_for_fitting']
    q=proof['checked_model_spike_quarantine']
    assert q['application']['model_cells_quarantined']==1 and q['earlier']['model_cells_quarantined']==3
    assert q['application']['matched_station_days_with_screened_model']==1
    assert q['earlier']['matched_station_days_with_screened_model']==3
    with xr.open_dataset(BytesIO(result['files'][0][1])) as out:
        actual=out[V].values[:,0,0]
        expected=gauge[V].values[:,0,0].copy()
        expected[GAPS]=raw[V].values[GAPS,1,1]*(1.65+ref_shift)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(actual[np.isfinite(gauge[V].values[:,0,0])],gauge[V].values[:,0,0][np.isfinite(gauge[V].values[:,0,0])])
        np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
        assert np.flatnonzero(out[V+'__recovered']).tolist()==GAPS
        return dict(A=A,B=B,whole_desktop=True,NetCDF=True,measured_days_preserved=58,
                    actual_final_fills=actual[GAPS].tolist(),receipt=q,prior_pairs=363)


def test_actual_spike_quarantine_and_independent_station_response(tmp_path):
    original=case(tmp_path/'raw')
    a=case(tmp_path/'only-A-day',move=3.7)
    b=case(tmp_path/'prior-gauge-only',ref_shift=.17)
    np.testing.assert_allclose(np.asarray(a['actual_final_fills'])-original['actual_final_fills'],[6.105,0.],rtol=0,atol=1e-9)
    assert np.all(np.asarray(b['actual_final_fills'])>original['actual_final_fills'])


def test_spike_replay_guard_measured_held_bad_interval_or_imputation(tmp_path):
    for flag,needle in [('fake-model','model provenance'),('old-clock','accumulation intervals'),
                       ('held','Missing checked earlier'),('imputation','not replacement'),
                       ('used-quarantine','cannot fill a missing measured station day')]:
        r=case(tmp_path/flag,bad=flag)
        assert needle in r['reason'],r

