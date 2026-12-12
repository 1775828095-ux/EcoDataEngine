"""Batch 5 exact raster consumers of an already verified unit conversion."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from test_batch002_entry_contracts import checked, grid, graph, node, V, LAT, LON, SLAT, SLON


@pytest.mark.parametrize("method",["raster_task.spatial.nearest","raster_task.spatial.xarray_cubic","raster_task.nonnegative"])
def test_real_raster_consumer_keeps_explicit_kelvin_after_converter(tmp_path,method):
    lon, lat = np.meshgrid(LON, LAT)
    warm = 9 + 8*(lat-LAT[0]) + 5*(lon-LON[0])
    src=grid(warm,unit="degC")
    is_projection=method.endswith("nonnegative")
    ly,lx = (LAT,LON) if is_projection else (SLAT,SLON)
    # Target geometry is independently declared; its field is not a value port.
    geom=grid(np.zeros((len(ly),len(lx))),lat=ly,lon=lx,identity="fixed-target-domain")
    scan,row=checked(tmp_path,{"a.nc":src,"geometry.nc":geom},
        graph(node("a","units.harmonize",["a.nc"],target_unit="K"),node("b",method,["a"])),
        resource={"target_grid":"geometry.nc"})
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    actual=field_workflows.selected_result(scan,row)
    raw=src[V].assign_attrs(units="K")+273.15
    if is_projection:
        expected=raw.values
    else:
        kind="cubic" if method.endswith("cubic") else "nearest"
        expected=raw.interp(lat=ly,lon=lx,method=kind).values
    with xr.open_dataset(BytesIO(actual["files"][0][1])) as product:
        assert product[V].attrs["units"]=="K"
        assert list(product[V].shape)==[len(ly),len(lx)]
        np.testing.assert_allclose(product[V].values,expected,atol=1e-7)
    if is_projection:
        step=next(r for r in actual["original_report"][0]["trace"] if r["operation"]==method)
        assert step["outputs"]["field"]["metadata"]["report"]["negative_projection_count"]==0


def test_source_metadata_cannot_stand_in_for_a_verified_conversion():
    ds=grid(np.full((10,10),281.0),unit="K").assign_attrs(verified_unit_conversion="K",algorithm_id="units.harmonize")
    c=AlgorithmContext((EcoDataBundle(ds),),V,"continuous",target_lat=tuple(SLAT),target_lon=tuple(SLON),
                       model_constraints={"unit":"degC"})
    single={"nodes":[node("b","raster_task.spatial.nearest",["source:0"])],"output":"b"}
    from ecodata.algorithms.registered_graph import execute_field_graph
    # The raw source does not get an execution-issued conversion receipt.
    with pytest.raises(ValueError,match="matching declared units"):
        execute_field_graph(single,platform_registry(),c,auto_bridge=False)
