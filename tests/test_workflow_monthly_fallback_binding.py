"""Batch 003 directed #93, with a frozen old fit and real positive/negative controls."""

from io import BytesIO

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_monthly_station_replay import A_MONTHLY, SITE, VAR, branch, output_report, rain

A = A_MONTHLY
B = 'fusion.series_missing_fallback'
MODEL = 'model-at-real-station-93'
HISTORIC = 'earlier-independent-gauge-93'
FALLBACK = 'independent-colocated-gauge-93'
PRIOR = pd.date_range('1997-01-01', '1997-12-31', freq='D')
CLOCK = pd.date_range('2001-01-01', periods=94, freq='D')
N = len(CLOCK)
HOLES = np.array([10, 34, 65])
MODIFIED = np.array([4, 33, 56, 90])


def rainfall(values, clock, source, **attrs):
    return rain(clock, values, source=source, grid=False, **attrs)


def cases():
    prior_x = 2 + (np.arange(len(PRIOR)) % 11) / 4
    prior_y = prior_x * (1.02 + PRIOR.month.to_numpy() / 17)
    ratios = np.array([prior_y[PRIOR.month == m].sum() / prior_x[PRIOR.month == m].sum() for m in range(1, 13)])
    counts = np.bincount(PRIOR.month.to_numpy())[1:].tolist()
    assert len(counts) == 12 and min(counts) == 28
    state = xr.Dataset({'monthly_ratio':('month', ratios)},coords={'month':np.arange(1, 13)},attrs=dict(
        ecodata_resource_role='state', ecodata_resource_for=MODEL, ecodata_resource_variable=VAR,
        calibration_source_id=MODEL, retained_entity_id=SITE, split='train', training_end='1997-12-31',
        retained_latitude=30.5, retained_longitude=110.5, unit='mm/day',
        synthetic_fixture='Ratios derived from distinct paired source histories before application'))
    history_model = rainfall(prior_x, PRIOR, MODEL, role='historical_simulation', link=MODEL)
    history_gauge = rainfall(prior_y, PRIOR, HISTORIC, measured=True, role='training_reference', link=HISTORIC)
    np.testing.assert_array_equal(history_model.time_bounds, history_gauge.time_bounds)
    return ratios, counts, state, history_model, history_gauge


def desktop(folder, sim, measured, state, *, fault=None, swapped=False):
    folder.mkdir()
    if fault == 'name-only':
        state = state.assign_attrs(calibration_source_id=FALLBACK, ecodata_resource_for=FALLBACK)
    if fault == 'equivalent-sources':
        measured = measured.assign_attrs(source_id=MODEL)
    if fault == 'overlapping-date':
        state = state.assign_attrs(training_end='2001-01-02')
    model_name, peer_name = ('z-model.nc','a-peer.nc') if swapped else ('a-model.nc','b-peer.nc')
    items = [(model_name,sim,VAR),(peer_name,measured,VAR),('c-state.nc',state,'monthly_ratio')]
    if fault == 'two-equivalent-states':
        items.append(('d-equivalent-state.nc',state.copy(), 'monthly_ratio'))
    for name, data, _ in items:
        data.to_netcdf(folder/name)
    scan,_ = Scanner().scan(folder)
    wanted={name: field for name,_,field in items}
    ids={row["name"]:next(f"D{i}.F{j}" for j,item in enumerate(row["fields"],1)
                          if item["name"]==wanted[row["name"]]) for i,row in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    graph=branch([('A', A, [ids[model_name]], {}), ('B', B, ['A', ids[peer_name]], {'primary_index':0})])
    request = dict(graph=graph,variable=VAR)
    if fault in {'name-only','overlapping-date'}:
        request['resource_bindings'] = {'fitted_state':ids['c-state.nc']}
    row=field_workflow_option(request,dict(id="frozen-batch003-93",field_workflow_protocol=protocol))
    verify(scan,[row])
    if not row.get("field_trial_passed"):
        raise ValueError(str(row["field_trials"][-1]["failure"]))
    product = selected_result(scan,row)
    report, = product['original_report']
    assert report['output_read_back'] and report['quality']=='QUALITY_ACCEPTED'
    ((_, payload),) = product['files']
    with xr.open_dataset(BytesIO(payload)) as handle:
        return handle.load(), report


def one(folder, setup, *, change_a=False, change_peer=False, complete=False, b_only=None,
        test_desktop=False, isolated=False):
    ratios, _, state, _, _ = setup
    x = np.arange(N, dtype=float)
    native_a = 2 + (x % 11) / 4 + 0.03 * np.cos(x)
    visible_input = native_a.copy()
    if not complete:
        visible_input[HOLES] = np.nan  # Simulated raw outage at known, fixed application days.
    if change_a:
        visible_input[MODIFIED] += .5
    peer = 6 + .3 * np.sin(1.2 * x) + (x % 7) / 5
    if change_peer:
        peer += 2.25  # perturb independent B data even where B must ignore it
    sim = rainfall(visible_input, CLOCK, MODEL)
    measured = rainfall(peer, CLOCK, FALLBACK, measured=True).assign_attrs(
        independent_instrument='colocated-independent-recording-channel-93')
    assert sim.attrs['source_id'] != measured.attrs['source_id'] and sim.attrs['station_id'] == measured.attrs['station_id']
    np.testing.assert_array_equal(sim.time_bounds, measured.time_bounds)
    bound = (tuple(sim.lat.values), tuple(sim.lon.values))
    context = AlgorithmContext((EcoDataBundle(sim),), VAR, 'continuous', *bound,
                               model_constraints=dict(unit='mm/day', nonnegative=True), parameters=dict(
                                   fitted_state=state, verified_station_target=station_target_from_dataset(measured,VAR)))
    control_a = UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,
        branch([('A',A,['source:0'],{})]), allow_method_replanning=False)
    independent = np.asarray(control_a.data.dataset[VAR])[:,0,0]
    assert control_a.report['connection']['status'] == 'QUALITY_ACCEPTED'
    expected_a = visible_input * ratios[CLOCK.month.to_numpy()-1]
    np.testing.assert_allclose(independent, expected_a, equal_nan=True)
    if b_only is not None:
        # Feed B its own already-filled result again with a still different peer.
        graph = branch([('B', B, ['source:0','source:1'], {'primary_index':0})])
        integration = AlgorithmContext((EcoDataBundle(b_only),EcoDataBundle(measured)), VAR, 'continuous',
                                       *bound, model_constraints=dict(unit='mm/day', nonnegative=True))
    else:
        from dataclasses import replace
        graph = branch([('A', A, ['source:0'], {}), ('B', B, ['A', 'source:1'], {'primary_index':0})])
        integration = replace(context, sources=(EcoDataBundle(sim), EcoDataBundle(measured)))
    result = UnifiedAlgorithmPipeline(platform_registry()).run_graph(integration, graph, allow_method_replanning=False)
    report = result.report
    assert report['connection']['status'] == 'QUALITY_ACCEPTED'
    export, _ = artifact(result.data.dataset, 'fallback93.nc', VAR)
    with xr.open_dataset(BytesIO(export[1])) as handle:
        ds = handle.load()
    xr.testing.assert_allclose(ds[VAR],result.data.dataset[VAR])
    report['output_read_back'] = True
    if test_desktop:
        try:
            actual, desktop_report = desktop(folder, sim, measured, state, swapped=isolated)
        except ValueError as exc:
            if isolated or 'Prior resources require an unambiguous application source' not in str(exc):
                raise
            report['desktop_public_entry'] = dict(verified=False, reason=str(exc))
        else:
            xr.testing.assert_allclose(actual[VAR],ds[VAR])
            assert output_report(desktop_report,B)['filled'] == (0 if complete else len(HOLES))
            step_a,step_b = (next(s for s in desktop_report['trace'] if s['operation']==o) for o in (A,B))
            assert any(edge['to'].endswith('.state') for edge in step_a['edges'])
            assert not any(edge['to'].endswith('.state') for edge in step_b['edges'])
            negatives = {}
            if isolated and not any((change_a,change_peer,complete)):
                expectations = {
                    'name-only':'actual monthly node',
                    'equivalent-sources':'uniquely bind',
                    'two-equivalent-states':'multiple approved',
                    'overlapping-date':'earlier training period',
                }
                for fault, expected in expectations.items():
                    try:
                        desktop(folder.with_name(fault), sim, measured, state, fault=fault)
                    except ValueError as exc:
                        assert expected in str(exc).casefold(), (fault, str(exc))
                        negatives[fault]=str(exc)
                    else:
                        raise AssertionError(f'Invalid state was accepted: {fault}')
            report['desktop_public_entry'] = dict(verified=True, state_port_on_A_only=True,
                swapped_file_order=isolated, negative_controls=negatives,
                scoring_status=desktop_report.get('formal_acceptance',{}).get('score',{}).get('status','not_scored'))
    trace = [x['operation'] for x in report['trace'] if x.get('status') == 'PASS']
    active = {n['id']: n for n in report['graph']['nodes']}
    out = ds[VAR].values[:,0,0]
    b = output_report(report, B)
    if b_only is None:
        assert active['B']['parents'][0] == 'A' and A in trace and B in trace
        a = output_report(report, A)
        assert a['prior_entity'] == SITE and a['prior_source_id'] == MODEL
        assert a['training_end'] == '1997-12-31' and a['reference_used'] is False
        expect = np.where(np.isfinite(expected_a),expected_a,peer)
        np.testing.assert_allclose(out, expect, rtol=1e-12, atol=1e-12)
        assert b['filled'] == (0 if complete else len(HOLES))
        assert b['retained_values_unchanged'] is True
    else:
        assert b['filled'] == 0
        np.testing.assert_array_equal(ds[VAR], b_only[VAR])
    np.testing.assert_array_equal(ds.time_bounds,sim.time_bounds)
    return ds, report, independent, native_a, peer


def test_two_station_inputs_route_prior_state_only_to_monthly_main_branch(tmp_path):
    fixture=cases()
    original, report, _, _, _ = one(tmp_path/"base",fixture,test_desktop=True,isolated=True)
    varied_a, _, _, _, _ = one(tmp_path/"moved-a",fixture,change_a=True,test_desktop=True,isolated=True)
    varied_b, _, _, _, _ = one(tmp_path/"moved-b",fixture,change_peer=True,test_desktop=True,isolated=True)
    values = original[VAR].values[:,0,0]
    np.testing.assert_array_equal(np.flatnonzero(values!=varied_a[VAR].values[:,0,0]),MODIFIED)
    np.testing.assert_array_equal(np.flatnonzero(values!=varied_b[VAR].values[:,0,0]),HOLES)
    assert len(report["desktop_public_entry"]["negative_controls"])==4
