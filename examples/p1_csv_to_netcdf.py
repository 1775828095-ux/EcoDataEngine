from __future__ import annotations

import json
from pathlib import Path

from ecodata.core.pipeline import P1Pipeline
from ecodata.io.readers import CsvReadConfig
from ecodata.temporal.resampling import LinearTimeConfig


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result = P1Pipeline().run(
        source=ROOT / "examples" / "p1_irregular_observations.csv",
        target=ROOT / "output" / "p1_hourly_pm25.nc",
        read_config=CsvReadConfig(
            dataset_id="p1-synthetic-irregular-pm25",
            source_name="P1 deterministic synthetic example",
            time_zone="Asia/Shanghai",
        ),
        time_config=LinearTimeConfig(frequency="1h"),
    )
    print(json.dumps({"passed": result.report.passed, **result.report.details}, indent=2))


if __name__ == "__main__":
    main()

