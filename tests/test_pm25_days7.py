import pandas as pd
import pytest

from tools.downstream.pm25_days7 import ARCHIVE, check, read


def test_original_severe_days_and_routes_agree():
    frame = check(read(ARCHIVE.parent / "pm7/attribution.csv"))
    assert len(frame) == 6240
    assert frame.before_severe.sum() == 46
    assert frame.after_severe.sum() == 51
    assert not (frame.before_severe & ~frame.after_severe).any()
    changed = frame.loc[frame.after_severe & ~frame.before_severe]
    assert changed.before_route.eq("original_background").all()
    assert changed.after_route.eq("idw").all()
    assert changed.high.sum() == changed.large_gap.sum() == 4
    assert set(changed.day) == {"2024-11-08", "2023-11-29", "2023-11-30",
                                "2021-11-07", "2021-12-14"}


def test_missing_days_and_reclassified_peaks_rejected():
    frame = read(ARCHIVE.parent / "pm7/attribution.csv")
    with pytest.raises(ValueError, match="missing days"):
        check(frame.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate day"):
        check(pd.concat([frame, frame.iloc[[0]]]))
    with pytest.raises(ValueError, match="peak annotation"):
        check(frame.assign(high=~frame.high))
