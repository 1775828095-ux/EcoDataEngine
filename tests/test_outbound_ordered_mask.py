import json
import math

from ecodata.core.outbound_samples import masked_column, OrderedMask
from ecodata.desktop import service, sample_values
from ecodata.algorithms.fusion_agent_evidence import Evidence


def test_order_zero_ties_missing_and_relative_bound():
    values = [-270., -1., -0.001, 0., 0., .0001, .099, .1, .5, .51, .99, 1., 2., 100., 1e100]
    for _ in range(100):
        out = sample_values.perturb(reversed(values))[::-1]
        assert len(out) == len(values)
        for i, (x, y) in enumerate(zip(values, out)):
            assert (x == 0 and y == 0) or (0 < abs(y/x-1) <= .02000001)
            if i:
                assert (x > values[i-1]) == (y > out[i-1])
    assert masked_column([None, math.nan, math.inf, 0]) == [None, None, None, 0.]
    assert masked_column([5e-324]) == [None]
    assert sample_values.export_sample(iter([None,math.nan,0,1,2]), limit=2)['perturbed_samples'][0] == 0


def test_stream_order_across_scales_and_repeat_values():
    mask = OrderedMask()
    values = [i / 100 for i in range(-1000,1001)]
    out = [mask(v) for v in values]
    assert all(x < y for x,y in zip(out,out[1:]))
    assert out == [mask(v) for v in values]


def test_narrow_temperatures_bound_displacement_by_range():
    values = [290., 290.2, 291., 291.]
    shifted = masked_column(values)
    assert all(0 < abs(x-y) <= .020001 for x,y in zip(values,shifted))
    assert shifted[0] < shifted[1] < shifted[2] == shifted[3]


def test_paired_evidence_keeps_local_values_and_missing_positions():
    e = Evidence({'a':[0, 1, 1, math.nan], 'b':[1, 2, 3, 4]}, [], {}, {})
    rows = e.sample()
    a,b,c,d = [r['values']['a'] for r in rows]
    assert a == 0 and b == c and b != 1 and d is None
    assert e.values['a'][1] == 1


def test_initial_summary_and_explicit_followup():
    task = dict(id='s',context=dict(pair_details=[dict(id='a',perturbed_samples=[-1,0,0,2])]),
                group_profiles={'g':dict(field_samples={'latitude':[42], 'rain':[0,0,1,2]})})
    summary = dict(stage='station_proposal', tasks=[task],
                   recommendation_evidence=[dict(perturbed_samples=[.11,.22])])
    approved = service.preview(summary)
    payload = json.loads(json.loads(approved.body)['messages'][1]['content'])
    field = payload['tasks'][0]['context']['pair_details'][0]
    assert 'perturbed_samples' not in field
    assert field['sample_summary'] == dict(n=4,zeros=2,negative=1,p10=-1,p50=0,p90=2)
    assert list(payload['tasks'][0]['group_profiles']['g']['field_summaries']) == ['rain']
    assert payload['recommendation_evidence'][0]['perturbed_samples'] == [.11,.22]
    assert task['context']['pair_details'][0]['perturbed_samples'] == [-1,0,0,2]
    assert service.preview(json.loads(approved.summary)).digest == approved.digest


def test_categorical_probe_never_converts_codes_to_continuous_values():
    from ecodata.desktop.holdout_plan import export_field
    result = export_field({'rows':[{}]}, 0, dict(name='land_use', data_kind='categorical'), phase='field_probe')
    assert result['basis'] == 'categorical_metadata_only' and not result['perturbed_samples']
