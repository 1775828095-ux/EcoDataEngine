"""Calendar A filled real daily slots; do not invent the raw clock for nearest."""
from dataclasses import replace
import pytest
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import node,run,V
from test_batch049_measured_calendar_month_recovery import inputs,A


def test_already_completed_native_daily_calendar_nearest_is_a_non_execution():
    source, ref, context=inputs()
    c=replace(context,model_constraints={"output_unit":"mm/day"})
    a=node("A",A,"source:0")
    b=node("B","baseline.temporal_nearest","A")
    good=run(c,a)
    assert int(good[V+"__recovered"].sum())==1
    with pytest.raises(ValueError) as no:run(c,a,b)
    rec=failure_feedback(no.value)["no_operation"]
    assert rec["reason_code"]=="VERIFIED_CALENDAR_RECOVERY_ALREADY_COMPLETE_FOR_NEAREST"
    assert rec["executed"] is False and rec["preserved_original_intervals"]
    for ctx,steps in [
        (replace(c,parameters={**c.parameters,"raster_successor_target_timestamps":[str(source.time.values[1])]}),(a,b)),
        (replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":ref.assign_attrs(split="holdout")}}),(a,b)),
        (replace(c,sources=(EcoDataBundle(good),)),(dict(b,parents=["source:0"]),)),
    ]:
        with pytest.raises(ValueError) as rejected:run(ctx,*steps)
        assert failure_feedback(rejected.value)["category"]!="no_new_information"
