"""NOAA ISD GF1 total and opaque coverage are separate fields.

ISD format, pp. 63–64. CALMET Table E-12 requires opaque tenths.
GF1's fifth digit is quality for the total, not an opaque-specific QC flag.
"""
from __future__ import annotations

import re


def opaque_tenths(record: str) -> int | None:
    """Only map explicit opaque oktas. Never take total, a remark or an obscuration code."""
    # The fixed header is 105 characters. REM / EQD / QNN are not additional fields.
    tail = record[105:]
    if not tail.startswith("ADD"):
        return None
    additional = re.split(r"REM|EQD|QNN", tail, maxsplit=1)[0]
    if additional.count("GF1") != 1:
        return None
    match = re.search(r"GF1(\d{2})(\d{2})(\d)\d{18}", additional)
    if match is None or match[3] not in "15":
        return None
    total, opaque = int(match[1]), int(match[2])
    if opaque > 8 or (total <= 8 and opaque > total):
        return None
    return round(10 * opaque / 8)
