"""End-to-end evidence for the remaining prior calibration and two-bias graph cases."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.autonomous_decision import Executor
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.prior_graph_replay import DOUBLE_CORRECTION
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import inventory


VAR = 'precipitation'
APP = 'source-balanced-precipitation'


def rain(start, length, coords, values, *, role=None):
    clock = pd.date_range(start, periods=length, freq='1D')
    timed = np.broadcast_to(np.asarray(values).reshape((length,) + (1,) * 2)
                               if np.asarray(values).ndim == 1 else values,
                             (length, len(coords[0]), len(coords[1]))).astype(float).copy()
    observed = role == 'training_reference'
    station = all(len(axis) == 1 for axis in coords)
    attrs = dict(source_id='rain-gauge-retained' if observed else APP, crs='EPSG:4326', time_basis='UTC')
    if station:
        attrs['station_id'] = 'S6-confirmed-same-geographic-station'
    if role:
        attrs.update(split='train', ecodata_resource_role=role, ecodata_resource_for=APP, ecodata_resource_variable=VAR)
        if observed:
            attrs['ecodata_resource_provenance'] = 'measured'
    time_bounds = np.column_stack([clock.values, (clock + pd.Timedelta(days=1)).values])
    ds = xr.Dataset({VAR: (('time','lat','lon'), timed, dict(
          units='mm/day', physical_variable='precipitation_amount', physical_definition='retained daily precipitation totals',
          data_kind='continuous', spatial_semantics='point' if station else 'cell_mean', temporal_semantics='accumulation',
          time_basis='UTC')), 'time_bounds': (('time','bnds'), time_bounds)},
          coords=dict(time=clock,lat=coords[0],lon=coords[1]),attrs=attrs)
    ds.time.attrs.update(standard_name='time', bounds='time_bounds')
    ds.time.encoding['units'] = ds.time_bounds.encoding['units'] = 'days since 2020-01-01'
    return ds


def desktop(folder, app, hist, ref, method, correction, *, upstream_parameters=None, target_grid=False):
    records = []
    fields = []
    for n, ds in enumerate((app,hist,ref), 1):
        path = folder/f'{n}.nc'
        ds.to_netcdf(path)
        clock = pd.DatetimeIndex(ds.time.values)
        records.append(dict(format='NetCDF',ref=(str(path),None,None,None),bytes=path.stat().st_size,
                            time_coverage=(clock[0].timestamp(),clock[-1].timestamp(),0,'gregorian'),
                            metadata=dict(ds.attrs),fields=[dict(name=VAR,unit='mm/day')]))
        fields.append(dict(id=f'source:{n-1}',field_id=f'D{n}.F1',variable=VAR))
    scan=dict(path=folder,rows=records,signature=tuple(inventory(folder)))
    row=dict(task='refit-history',scope=dict(variable=VAR),field_workflow=True,field_bindings=fields,
             graph=dict(nodes=[dict(id='a',algorithm=method,parents=['source:0'],parameters=upstream_parameters or {}),
                               dict(id='b',algorithm=correction,parents=['a'],parameters={'replay_training_prefix':True})],output='b'),
             resource_bindings=dict(historical_simulation='D2.F1',training_reference='D3.F1',
                                    **({'target_grid':'D3.F1'} if target_grid else {})))
    if not target_grid:
        from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
        from ecodata.desktop.scan import Scanner
        from ecodata.desktop.workflow_alternatives import include_training_resources

        scan, _ = Scanner().scan(folder)
        checked = {}
        file_id = {}
        for i, item in enumerate(scan['rows'], 1):
            j, field = next((j, field) for j, field in enumerate(item['fields'], 1) if field['name'] == VAR)
            ident = f'D{i}.F{j}'
            file_id[item['name']] = ident
            checked[ident] = dict(variable_name=VAR, header=field.get('original_header', VAR))
        source = file_id['1.nc']
        protocol = make_field_workflow_protocol(scan, {'fields':[source]}, {}, checked)
        include_training_resources(scan, protocol, checked)
        proposed = row['graph']
        proposed['nodes'][0]['parents'] = [source]
        proposed['nodes'][1]['parameters'] = {}  # never set the opt-in or historical IDs in the proposal
        row = field_workflow_option(dict(graph=proposed), dict(id='refit-history',field_workflow_protocol=protocol))
        assert row['automatic_connections'][-1]['role'] == 'same_upstream_prior'
        assert row['graph']['nodes'][-1]['parameters']['replay_training_prefix'] is True
        assert row['resource_bindings'] == {'training_reference':file_id['3.nc'],'historical_simulation':file_id['2.nc']}
    return scan,row


@pytest.mark.parametrize('method,correction,slope,offset',[
    ('reconstruction.daily_linear','bias.prior_series_ratio',1.4,0.),
    ('reconstruction.daily_linear','bias.prior_series_affine',1.3,.25),
    ('constraint.declared_range_projection','bias.prior_series_affine',1.2,.42),
],ids=['66-daily-ratio','68-daily-affine','75-clipped-affine'])
def test_exact_station_directions_readback(tmp_path,method,correction,slope,offset):
    coords=([30.1],[110.2])
    raw=1.+np.arange(32)*.33
    historical=2.+np.arange(64)*.2
    expected_a=np.clip(raw,1.8,8.2) if method.startswith('constraint.') else raw
    was_processed=np.clip(historical,1.8,8.2) if method.startswith('constraint.') else historical.copy()
    app=rain('2025-02-01',len(raw),coords,raw)
    hist=rain('2024-02-01',len(historical),coords,historical,role='historical_simulation')
    independent=rain('2024-02-01',len(historical),coords,slope*was_processed+offset,role='training_reference')
    if method.startswith('reconstruction.'):
        app[VAR].values[5,0,0]=np.nan
        hist[VAR].values[7,0,0]=np.nan
    scan,row=desktop(tmp_path,app,hist,independent,method,correction,
                     upstream_parameters={'target_valid_range':[1.8,8.2]} if method.startswith('constraint.') else None)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    result=field_workflows.selected_result(scan,row)
    evidence=result['original_report'][0]['resources']['prior_graph_replay']
    assert evidence['operations']==[method] and evidence['training_records']==64
    assert evidence['used_application_values_for_fitting'] is False
    with xr.open_dataset(BytesIO(result['files'][0][1])) as actual:
        np.testing.assert_allclose(actual[VAR].values[:,0,0],slope*expected_a+offset,atol=1e-9)


def test_78_conservative_then_monthly_refits_independent_per_cell_state(tmp_path):
    fine=([30.,30.2,30.4,30.6],[110.,110.2,110.4,110.6])
    coarse=([30.1,30.5],[110.1,110.5])
    clock=pd.date_range('2024-01-01','2024-12-31',freq='D')
    histvals=2.+np.arange(len(clock))*.005
    appvals=3.+np.arange(40)*.1
    spatial_factor=np.asarray([[1.1,1.2],[1.3,1.4]])
    factor=np.asarray(clock.month)*.02
    observed_vals=histvals[:,None,None]*(spatial_factor[None,:,:]+factor[:,None,None])
    app=rain('2025-01-01',len(appvals),fine,appvals)
    hist=rain('2024-01-01',len(histvals),fine,histvals,role='historical_simulation')
    ref=rain('2024-01-01',len(histvals),coarse,observed_vals,role='training_reference')
    scan,row=desktop(tmp_path,app,hist,ref,'spatial.regrid.conservative','bias.prior_series_monthly_ratio',target_grid=True)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    result=field_workflows.selected_result(scan,row)
    with xr.open_dataset(BytesIO(result['files'][0][1])) as actual:
        factors=np.asarray(actual.time.dt.month)*.02
        expected=appvals[:,None,None]*(spatial_factor[None,:,:]+factors[:,None,None])
        assert actual[VAR].shape==(40,2,2)
        np.testing.assert_allclose(actual[VAR].values,expected,rtol=5e-8)
        np.testing.assert_array_equal(actual.time_bounds.values,app.time_bounds.values)


@pytest.mark.parametrize('a,b',[
    ('bias.xsdba_dqm','bias.prior_series_affine'),
    ('fusion.station_grid_affine','bias.prior_series_monthly_ratio'),
    ('bias.prior_series_affine','bias.xsdba_dqm'),
    ('bias.xsdba_dqm','bias.xsdba_eqm'),
],ids=['69-dqm-affine','72-station-month','73-affine-dqm','80-dqm-eqm'])
def test_duplicate_calibration_never_executes_any_correction_node(a,b):
    ds=rain('2025-01-01',16,([30.1],[110.2]),np.arange(16)+1)
    context=AlgorithmContext((EcoDataBundle(ds),EcoDataBundle(ds)),VAR,'continuous')
    run=Executor(context,platform_registry(),defer_resource_preparation=True)
    recs={'s0':dict(operation='source',parents=[],parameters={'source':'source0'}),
          's1':dict(operation='source',parents=[],parameters={'source':'source1'}),
          'n0':dict(operation=a,parents=['s0','s1'] if a.startswith('fusion.') else ['s0'],parameters={}),
          'n1':dict(operation=b,parents=['n0'],parameters={})}
    with pytest.raises(ValueError,match='same independent locked acceptance'):
        run.execute(recs,'n1')
    assert run.calls==0


def test_monthly_refit_must_not_invent_unobserved_months(tmp_path):
    coords=([30.1],[110.2])
    app=rain('2025-02-01',24,coords,np.arange(24)*.1+2.)
    # This complete series still lacks December. Completeness for the
    # algorithm is all 12 observed months, not simply a finite array.
    historical=np.arange(315)*.003+3.
    hist=rain('2024-01-01',len(historical),coords,historical,role='historical_simulation')
    ref=rain('2024-01-01',len(historical),coords,historical*1.3,role='training_reference')
    scan,row=desktop(tmp_path,app,hist,ref,'reconstruction.daily_linear','bias.prior_series_monthly_ratio')
    field_workflows.verify(scan,[row])
    assert not row['field_trial_passed']
    assert 'at least two matched dates in every calendar month' in row['description']


def test_xsdba_actual_result_is_marked_before_a_second_independent_plugin_can_consume_it():
    from dataclasses import replace

    reg=platform_registry()
    a,b=reg.get('bias.xsdba_dqm'),reg.get('bias.xsdba_eqm')
    if a.spec.status!='available':
        pytest.skip('Installed xsdba is needed for the real DQM fit')
    coords=([30.1],[110.2])
    x=np.arange(64,dtype=float)
    v=2.+.3*np.sin(x*.7)+.02*x
    ds=rain('2025-01-01',64,coords,v)
    historical=rain('2024-01-01',64,coords,v,role='historical_simulation')[VAR].assign_attrs(
        **{**ds[VAR].attrs,'split':'train'})
    observed=rain('2024-01-01',64,coords,v*1.3,role='training_reference')[VAR].assign_attrs(
        **{**ds[VAR].attrs,'split':'train'})
    c=AlgorithmContext((EcoDataBundle(ds),),VAR,'continuous',parameters=dict(
        historical_simulation=historical,training_reference=observed,nquantiles=10))
    assert a.compatibility(c).eligible and b.compatibility(c).eligible
    already=a.run(c).data
    assert np.isfinite(already.dataset[VAR].values).all()
    assert already.dataset.attrs['bias_adjustment_applied'] == 'bias.xsdba_dqm'
    decision=b.compatibility(replace(c,sources=(already,)))
    assert not decision.eligible and DOUBLE_CORRECTION in decision.reasons


def test_prior_ratio_replays_the_single_nonnegative_precipitation_projection():
    """Regression probe; the separate NOAA audit checks real input numerics."""
    from dataclasses import replace

    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.core.schemas import EcoDataBundle

    coords = ([30.1], [110.2])
    current = rain("2025-02-01", 4, coords, [-1.,2.,-3.,4.])
    current.attrs["source_role"] = "forecast"
    historical = rain("2024-02-01", 4, coords, [-1.,2.,-3.,4.], role="historical_simulation")
    historical.attrs["source_role"] = "forecast"
    reference = rain("2024-02-01",4,coords,[1.,2.,3.,6.],role="training_reference")
    context = AlgorithmContext((EcoDataBundle(current),),VAR,"continuous",parameters={
        "prior_resources":{"historical_simulation":historical,"training_reference":reference}})
    first = dict(id="a",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    second = dict(id="b",algorithm="bias.prior_series_ratio",parents=["a"],parameters={"replay_training_prefix":True})
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    output = pipe.run_graph(context,dict(nodes=[first,second],output="b"),allow_method_replanning=False)
    np.testing.assert_array_equal(output.data.dataset[VAR].values.ravel(),[0.,4.,0.,8.])
    proof = output.report["resource_preparation"]["prior_graph_replay"]
    assert proof["clipped_application_values"] == proof["clipped_historical_values"] == 2
    stale = xr.Dataset({"mean_ratio": 1.4},attrs=dict(training_end="2024-02-04",calibration_source_id=APP))
    with pytest.raises(ValueError,match="requires a new ratio from the same earlier projection"):
        pipe.run_graph(replace(context,parameters=dict(context.parameters,fitted_state=stale)),
            dict(nodes=[first,{**second,"parameters":{}}],output="b"),allow_method_replanning=False)
    for bad in ("measured",""):
        blocked = current.assign_attrs(source_role=bad)
        with pytest.raises(ValueError,match="confirmed daily precipitation forecast"):
            pipe.run_graph(replace(context,sources=(EcoDataBundle(blocked),)),
                dict(nodes=[first],output="a"),allow_method_replanning=False)


@pytest.mark.parametrize("boundary", [1., -1.])
def test_projected_affine_requires_same_prior_and_a_nonnegative_zero_boundary(boundary):
    """Scope-specific regression; the separate NOAA audit uses measured pairs."""
    from dataclasses import replace

    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.core.schemas import EcoDataBundle

    coords = ([30.1], [110.2])
    actual = rain("2025-02-01",4,coords,[-1.,2.,-3.,4.])
    actual.attrs["source_role"] = "forecast"
    historical = rain("2024-02-01",4,coords,[1.,2.,3.,4.],role="historical_simulation")
    historical.attrs["source_role"] = "forecast"
    reference = rain("2024-02-01",4,coords,np.array([2.,4.,6.,8.])+boundary,role="training_reference")
    context = AlgorithmContext((EcoDataBundle(actual),),VAR,"continuous",parameters={
        "prior_resources":{"historical_simulation":historical,"training_reference":reference}})
    a = dict(id="a",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    b = dict(id="b",algorithm="bias.prior_series_affine",parents=["a"],parameters={"replay_training_prefix":True})
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    graph = dict(nodes=[a,b],output="b")
    if boundary < 0:
        with pytest.raises(ValueError,match="cannot produce negative precipitation at the zero boundary"):
            pipe.run_graph(context,graph,allow_method_replanning=False)
        return
    result = pipe.run_graph(context,graph,allow_method_replanning=False)
    np.testing.assert_array_equal(result.data.dataset[VAR].values.ravel(),[1.,5.,1.,9.])
    proof = result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["affine_coefficients"] == {"slope":2.,"intercept":1.}
    stale = xr.Dataset(dict(affine_slope=1.0,affine_intercept=2.0),
                       attrs=dict(training_end="2024-02-04",calibration_source_id=APP))
    with pytest.raises(ValueError,match="requires a new affine fit from the same earlier projection"):
        pipe.run_graph(replace(context,parameters=dict(context.parameters,fitted_state=stale)),
                       dict(nodes=[a,{**b,"parameters":{}}],output="b"),allow_method_replanning=False)


def test_monthly_after_nonnegative_projection_uses_exact_daily_station_history():
    from dataclasses import replace

    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.core.schemas import EcoDataBundle

    axes = ([30.1], [110.2])
    n = 365
    dates = pd.date_range("2023-01-01", periods=n)
    raw = np.where(np.arange(n) % 5 == 0, -1., 2.)
    expected_by_month = np.arange(1,13) / 10.
    hist = rain("2023-01-01", n, axes, raw, role="historical_simulation")
    hist.attrs["source_role"] = "forecast"
    true = rain("2023-01-01", n, axes, np.maximum(raw,0) * expected_by_month[dates.month-1],
                role="training_reference")
    app = rain("2025-01-30", 4, axes, [-1.,4.,2.,3.]).assign_attrs(source_role="forecast")
    priors = {"historical_simulation":hist,"training_reference":true}
    c = AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",parameters={"prior_resources":priors})
    a = dict(id="a",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    b = dict(id="b",algorithm="bias.prior_series_monthly_ratio",parents=["a"],parameters={"replay_training_prefix":True})
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    graph = dict(nodes=[a,b],output="b")
    outputs = pipeline.run_graph(c,graph,allow_method_replanning=False)
    np.testing.assert_allclose(outputs.data.dataset[VAR].values.ravel(),[0.,.4,.4,.6])
    receipt = outputs.report["resource_preparation"]["prior_graph_replay"]
    assert receipt["operations"] == [a["algorithm"]] and receipt["confirmed_calendar_months"] == list(range(1,13))
    assert receipt["measured_reference_unmodified"] and not receipt["used_application_values_for_fitting"]
    stale = xr.Dataset({"monthly_ratio":("month",expected_by_month)},coords={"month":np.arange(1,13)},
                       attrs=dict(training_end="2023-12-31",calibration_source_id=APP))
    with pytest.raises(ValueError, match="new monthly ratios from the same earlier"):
        pipeline.run_graph(replace(c,parameters=dict(c.parameters,fitted_state=stale)),
            dict(nodes=[a,{**b,"parameters":{}}],output="b"),allow_method_replanning=False)
    missing = {name:i.sel(time=slice(None,"2023-11-30")) for name,i in priors.items()}
    with pytest.raises(ValueError, match="at least two matched dates in every calendar month"):
        pipeline.run_graph(replace(c,parameters={"prior_resources":missing}),graph,allow_method_replanning=False)
