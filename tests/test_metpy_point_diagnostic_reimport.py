"""Saved modeled point estimates retain, but never auto-match, their components."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.discovery import discover
from ecodata.desktop.scan import Scanner
from ecodata.core.schemas import EcoDataBundle
from ecodata.models.scientific_schema import match_fields
from test_remediation003_actual_model_points_metpy import VAR, artifact, fixture, graph, run

DIAGNOSTICS=("metpy_point_live_background","metpy_point_measured_residual")


@pytest.mark.parametrize("phase",[0,1])
def test_model_diagnostics_remain_linked_but_not_physical_matches_after_reimport(tmp_path,phase):
    context,_,_,_,a,b=fixture(phase)
    if phase:
        raw=context.sources[0].dataset.copy(deep=True)
        raw[VAR].attrs["ancillary_variables"]=f"missing_source_flag {VAR}"
        context=replace(context,sources=(EcoDataBundle(raw),context.sources[1]))
    result=run(context,graph(a,b)).data.dataset
    name,blob=artifact(result,"reimport_model_product.nc",VAR)[0]
    selected=tmp_path/name
    selected.write_bytes(blob)
    scan,_=Scanner().scan(tmp_path)
    summary,_=discover(scan,"data_only")
    row,=scan["rows"]
    entry,=summary["sources"]
    fields={v["name"]:v for v in row["fields"]}
    preview={v["variable_name"]:v for v in entry["fields"]}
    assert row["metadata"]["source_role"]=="model_estimate"
    assert fields[VAR]["metadata_role"]==preview[VAR]["metadata_role"]=="physical_candidate"
    refs={v["target"] for v in fields[VAR]["variable_references"] if v["relation"]=="ancillary_variables"}
    assert refs==set(DIAGNOSTICS)
    with xr.open_dataset(selected) as saved:
        requested=[dict(name=VAR,standard_name="air_temperature",unit="K"),
                   *(dict(name=k,unit="K") for k in DIAGNOSTICS)]
        mapping,_=match_fields(saved,requested)
        assert mapping=={VAR:VAR}
        for k in DIAGNOSTICS:
            assert fields[k]["metadata_role"]==preview[k]["metadata_role"]=="ancillary"
            assert saved[k].attrs["source_role"]=="model_diagnostic"
            np.testing.assert_array_equal(saved[k].values,result[k].values)
        np.testing.assert_array_equal(saved[VAR].values,result[VAR].values)
        np.testing.assert_array_equal(saved.time,result.time)
