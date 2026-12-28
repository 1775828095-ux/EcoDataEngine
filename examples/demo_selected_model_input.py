"""Replay the Streamlit workflow on the existing real water monitoring CSV."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from ecodata.io.structures import read_structure
from ecodata.recognition import recognise_file


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "水环境数据复用包_2026-09-30/02_整理数据/manual_2021_2025_multianalyte_source.csv"
OUTPUT = ROOT / "output/p4/selected_model_input_demo"


def main():
    upload = SimpleNamespace(name=SOURCE.name, getvalue=SOURCE.read_bytes)
    with patch("streamlit.file_uploader", return_value=[upload]):
        app = AppTest.from_file(str(ROOT / "src/ecodata/interface/app.py"), default_timeout=60).run()
        next(x for x in app.radio if x.label == "输出目标").set_value("环境模型").run()
        next(x for x in app.selectbox if x.label == "目标模型").set_value("WASP").run()
        next(x for x in app.selectbox if x.label == "我要把当前数据转换成哪一种模型输入").set_value("water_quality_state").run()
        next(x for x in app.button if x.label == "执行数据转换").click().run()
        assert not app.exception and not app.error, (app.exception, app.error)
        result = app.session_state["task_result"]
        assert result.report["模型需求匹配"]["ready"]
        assert result.report["模型需求匹配"]["scope"] == "selected_input"
        content, _, _ = result.export("NetCDF")
        output = read_structure("result.nc", content)
        original, info = recognise_file(SOURCE.name, SOURCE.read_bytes())
        for name in info.variables:
            if original[name].dtype.kind in "biuf":
                np.testing.assert_array_equal(output[name], original[name])
            else:
                np.testing.assert_array_equal(output[name].values.astype(str), original[name].values.astype(str))
            assert output[name].attrs.get("units") == original[name].attrs.get("units")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "wasp_water_quality_state_standardized.nc").write_bytes(content)
        (OUTPUT / "matching_report.json").write_bytes(result.report_bytes())
        print({"input": str(SOURCE), "rows": dict(original.sizes), "variables": len(info.variables),
               "output_bytes": len(content), "all_values_and_units_preserved": True,
               "runtime_seconds": result.runtime_seconds, "output": str(OUTPUT)})


if __name__ == "__main__":
    main()
