"""Frozen UTC cycles for the three WRF development cases."""
from datetime import datetime, timedelta
import os

CYCLES = ("20230331", "20230630", "20230930")
DAY = os.environ.get("EDE_WRF_DAY", CYCLES[0])
if DAY not in CYCLES:
    raise ValueError("unregistered EDE_WRF_DAY")
START = datetime.strptime(DAY, "%Y%m%d")
END = START + timedelta(hours=3)
PREVIOUS = (START - timedelta(days=1)).strftime("%Y%m%d")
LABEL = "W23" if DAY == CYCLES[0] else "W23_" + DAY[4:]
