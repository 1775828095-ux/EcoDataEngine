"""Frozen UTC cycles for WRF development and held-out verification."""
from datetime import datetime, timedelta
import os

HOLDOUT_DAY = "20231231"
CYCLES = ("20230331", "20230630", "20230930", HOLDOUT_DAY)
REVIEW_DAYS = ("20230417","20231017","20231117")
FOLLOWUP_DAYS = ("20230517",)  # 20230817 failed the source-vintage check
EXTRA_DAYS = ("20230901", "20231201")  # 20230601 failed the source-vintage check
if __package__:
    from .wrf_expansion import eligible as eligible_expansion_days
else:
    from wrf_expansion import eligible as eligible_expansion_days

EXPANSION_DAYS = eligible_expansion_days()
DAY = os.environ.get("EDE_WRF_DAY", CYCLES[0])
if DAY not in (*CYCLES, *REVIEW_DAYS, *FOLLOWUP_DAYS, *EXTRA_DAYS, *EXPANSION_DAYS):
    raise ValueError("unregistered EDE_WRF_DAY")
START = datetime.strptime(DAY, "%Y%m%d")
END = START + timedelta(hours=3)
PREVIOUS = (START - timedelta(days=1)).strftime("%Y%m%d")


def cycle_label(day):
    return "W23" if day == CYCLES[0] else "W23_" + day[4:]


LABEL = cycle_label(DAY)
