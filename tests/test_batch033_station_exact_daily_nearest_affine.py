"""B33 #098 exact ordinary station affine consumes actual daily total selection."""
from contextlib import ExitStack
from io import BytesIO
import numpy as np
import xarray as xr
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_workflow_station_grid_pairs import _write

V='precip';A='temporal.raster_nearest';B='fusion.station_grid_affine'; GAPS=[8,21]
REG=platform_registry()

def scoped(path,move=0.,older=0.,bad=None,baseline=False):
    path.mkdir()
    native=_write(path,'a-model.nc','model','2023-12-31',62,right=True)
    old=_write(path,'b-older-native.nc','model','2019-12-31',368,right=True,role="historical_simulation",link="model")
    gauge=_write(path,'c-original-gauge.nc','gauge','2024-01-01',60,right=True,station=True,holes=tuple(GAPS),
                 role="observations",link="model",factor=1.5)
    older_gauge=_write(path,'d-earlier-independent-gauge.nc','gauge','2020-01-01',366,right=True,
                       station=True,role="training_reference",link="gauge",
                       values=(1.57*old[V].values[1:-1,1:2,1:2]+2.+older))
    for x in (native,old):
        x.attrs['source_role']='simulation';x[V].attrs['spatial_semantics']='grid_estimate'
    older_gauge.attrs['ecodata_resource_provenance']='measured'
    native[V].values[GAPS[0]+1,1,1]+=move
    timings=gauge.time.values
    if bad=="shift":
        timings=timings+np.timedelta64(1,'h')
    elif bad=="different-present-days":
        timings=native.time.values[:-2]
    elif bad=="held":
        older_gauge.attrs['split']='holdout'
    elif bad=="non-model":
        native.attrs["source_role"]="measured"
    elif bad=="early-mismatch":
        older_gauge=older_gauge.isel(time=slice(1,None))
        older_gauge=older_gauge.assign_coords(time=older_gauge.time.values+np.timedelta64(1,'h'))
        older_gauge["time_bounds"].values[:]+=np.timedelta64(1,'h')
        older_gauge.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    for c,n in [(native,'a-model.nc'),(old,'b-older-native.nc'),(older_gauge,'d-earlier-independent-gauge.nc')]:
        c.to_netcdf(path/n)
    t=xr.Dataset({'approved_utc_clock':('time',np.arange(len(timings)),{'units':'1'})},
        coords={'time':timings},attrs=dict(source_id='independent-approved-station-clock',source_role='target_geometry',time_basis='UTC'))
    t.to_netcdf(path/'e-approved-clock.nc')
    scan,_=Scanner().scan(path)
    ids={r['name']:next(f'D{i}.F{j}' for j,d in enumerate(r['fields'],1) if d['name'] in {V,'approved_utc_clock'})
         for i,r in enumerate(scan['rows'],1)}
    checked={f:dict(variable_name='approved_utc_clock' if n.startswith('e-') else V) for n,f in ids.items()}
    pro=make_field_workflow_protocol(scan,dict(fields=[ids['a-model.nc'],ids['c-original-gauge.nc'],ids['e-approved-clock.nc']]),{},checked)
    include_training_resources(scan,pro,checked)
    g=dict(nodes=[dict(id='daily',algorithm=A,parents=[ids['a-model.nc']],parameters={}),
                  dict(id='affine',algorithm=B,parents=['daily'],parameters={})],output='affine')
    r=field_workflow_option(dict(graph=g,resource_bindings=dict(target_time=ids['e-approved-clock.nc'])),
        dict(id="same-verified-real-clock-station-affine",field_workflow_protocol=pro))
    if bad or baseline:
        try:
            with ExitStack() as st:
                c,g,_=bind_workflow_inputs(scan,r['field_bindings'],r['graph'],st,full=True,registry=REG,variable=V,
                    task_id=r['task'],resources=r.get('resource_bindings'))
                UnifiedAlgorithmPipeline(REG).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
        except ValueError as exc:
            return dict(refusal=str(exc))
        raise AssertionError('Invalid native station clock not rejected')
    verify(scan,[r])
    assert r['field_trial_passed'], r['field_trials']
    chosen=selected_result(scan,r)
    report=chosen['original_report'][0]
    assert report['output_read_back'] and not report.get('formal_acceptance')
    assert [u['algorithm'] for u in report['executed_graph']['nodes']]==[A,B]
    fit=next(t['outputs']['field']['metadata']['report'] for t in report['trace'] if t['operation']==B)
    assert fit['training_pairs']==366 and not fit['reference_used']
    lineage=fit['historical_replay']
    assert set(lineage['operations'])=={A} and not lineage['application_labels_used_for_fitting']
    prove=lineage['exact_nearest_daily_selection']
    assert prove['application_source_days']==62 and prove['application_used_model_days']==60
    assert prove['earlier_source_days']==368 and prove['earlier_used_model_days']==366
    with xr.open_dataset(BytesIO(chosen['files'][0][1])) as o:
        actual=o[V].values[:,0,0]
        orig=gauge[V].values[:,0,0]
        want=orig.copy();want[GAPS]=1.57*native[V].values[np.array(GAPS)+1,1,1]+2.+older
        np.testing.assert_allclose(actual,want,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(o.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(actual[np.isfinite(orig)],orig[np.isfinite(orig)])
        np.testing.assert_array_equal(np.flatnonzero(o[V+'__recovered']),GAPS)
        return dict(ordinary_desktop=True,NetCDF=True,station_unmodified_original_days=58,
                    mm_per_day=actual[GAPS].tolist(),prior_fits=366,receipt=prove)

def test_exact_station_affine_same_clock_selection_and_independent_earlier_fit(tmp_path):
    p=scoped(tmp_path/'ordinary')
    a=scoped(tmp_path/'one-grid-cell-moved',move=4.)
    b=scoped(tmp_path/'one-prior-source-only',older=.7)
    np.testing.assert_allclose(np.asarray(a['mm_per_day'])-p['mm_per_day'],[6.28,0.],rtol=0,atol=1e-9)
    np.testing.assert_allclose(np.asarray(b['mm_per_day'])-p['mm_per_day'],.7,rtol=0,atol=1e-9)

def test_station_affine_exact_date_protocol_rejects_wrong_or_protected_input(tmp_path):
    for error,hint in [('shift','cannot move'),('different-present-days','explicit original station UTC'),
                       ('held','Missing checked earlier'),('non-model','original model provenance'),
                       ('early-mismatch','matching original station/model')]:
        r=scoped(tmp_path/error,bad=error)
        assert hint in r['refusal'],r

