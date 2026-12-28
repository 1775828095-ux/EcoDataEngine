from pathlib import Path
import sys

import pandas as pd
import pytest


@pytest.mark.parametrize('bad',[-99.,-1.,float('nan')])
def test_precipitation_writer_never_turns_missing_reference_into_dry_weather(bad):
    folder=Path(__file__).resolve().parents[1]/'examples/paper_experiments'
    sys.path.insert(0,str(folder))
    import exp3_swatplus_downstream as experiment
    frame=pd.DataFrame(dict(year=[2010],jday=[1],v1=[bad]))
    with pytest.raises(ValueError,match='input integrity'):
        experiment._format_weather_table(['title','columns','1 0 0 0 0'],frame)


def test_temperature_sentinel_is_rejected_but_subzero_temperature_is_retained():
    folder=Path(__file__).resolve().parents[1]/'examples/paper_experiments'
    sys.path.insert(0,str(folder))
    import exp3_swatplus_downstream as experiment
    frame=pd.DataFrame(dict(year=[2010],jday=[1],v1=[-99.],v2=[-10.]))
    with pytest.raises(ValueError,match='input integrity'):
        experiment._format_weather_table(['title','columns','1 0 0 0 0'],frame,is_temp=True)
    frame['v1']=-5.
    text=experiment._format_weather_table(['title','columns','1 0 0 0 0'],frame,is_temp=True)
    assert '-5.00' in text and '-10.00' in text
