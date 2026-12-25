"""Calendar and control integrity without a native executable."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'downstream'))
try:
    from swat_arms import change_rain
    from swat_calendar import same_columns
finally:
    sys.path.pop(0)


@pytest.mark.parametrize('year', [2014,2019,2020])
def test_preserve_other_precipitation_dates_and_check_every_input_day(tmp_path,year):
    dates = pd.date_range(f'{year}-01-01',f'{year}-12-31')
    source = tmp_path/'gauge.pcp'
    start = f'header\nline2\nline3\n{year-1} 365 9.50\n'
    end = f'{year+1} 1 5.25\n'
    source.write_bytes((start+''.join(f'{year} {d} 1.00\n' for d in dates.dayofyear)+end).encode())
    data = pd.Series(2.,index=dates)
    with pytest.raises(ValueError):
        change_rain(source,data.iloc[:-1],year=year)
    change_rain(source,data,year=year)
    assert source.read_bytes().startswith(start.encode()) and source.read_bytes().endswith(end.encode())
    assert source.read_text().count('2.00') == len(dates)


def test_reuse_only_identical_arm_and_calendar(tmp_path):
    base, current = tmp_path/'old',tmp_path/'new'
    table = pd.DataFrame(dict(date=['2019-01-01','2019-01-02'], single=[1,2], fixed=[1,2],
                              uniform=[2,2], candidate=[3,4],delivered=[1,2]))
    for dest in (base,current):
        (dest/'policy').mkdir(parents=True)
        table.to_csv(dest/'policy/z.csv',index=False)
    table.loc[0,'delivered'] = 3
    table.to_csv(current/'policy/z.csv',index=False)
    assert same_columns(base,current,['z']) == {'single','fixed','uniform','candidate'}
    table.iloc[::-1].to_csv(current/'policy/z.csv',index=False)
    with pytest.raises(ValueError,match='Different primary'):
        same_columns(base,current,['z'])
