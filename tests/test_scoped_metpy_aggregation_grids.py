"""A scoped MetPy target is distinct from coarsening bins and not an areal measurement."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.open_source_stations import METPY_TARGET_ROLE
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

A = "station.metpy_linear"
V = "temperature"
CLOCK = np.datetime64("2024-03-14T09:00", "ns")


def geometry(n, step):
    return xr.Dataset(coords=dict(lat=31.15+step/2+np.arange(n)*step,
                                  lon=-104.9+step/2+np.arange(n)*step),
                      attrs=dict(crs="EPSG:4326"))


def fixture():
    fine, coarse = geometry(8, .1), geometry(4, .2)
    bound = geometry(8,.1).assign_coords(time=xr.DataArray(CLOCK,attrs={"timezone":"UTC"}))
    bound[V] = (("lat","lon"), np.full((8,8),310.),
                dict(units="K",physical_variable="air_temperature",data_kind="continuous",
                     spatial_semantics="grid_estimate",temporal_semantics="instantaneous"))
    observations = pd.DataFrame(dict(latitude=[31.05,31.04,32.07,32.05,31.52,31.66],
                              longitude=[-105.04,-103.94,-105.02,-103.96,-104.57,-104.32],
                              value=[283.,286.,285.,288.,291.,283.],
                              time=["2024-03-14T09:00:00Z"]*6, split="train",unit="K"))
    observations.attrs.update(source_role="measured",source_id="independent-station-fixture",time_basis="UTC")
    case=AlgorithmContext((EcoDataBundle(bound),),V,"continuous",
        tuple(coarse.lat.values),tuple(coarse.lon.values), observations=observations,model_constraints={"unit":"K"},
        parameters=dict(observation_crs="EPSG:4326",target_grid=coarse,**{METPY_TARGET_ROLE:fine}))
    return case, fine, coarse


@pytest.mark.parametrize("method", ["min", "max", "median", "mean"])
def test_real_fine_metpy_to_scoped_coarse_sample_statistics(method):
    case,fine,coarse=fixture()
    reg=platform_registry()
    a = reg.get(A).run(case)
    assert a.report["target_geometry_source"]=="explicit_scoped_station_interpolation_target_grid"
    assert not a.report["parent_numeric_values_used"] and a.report["outside_station_hull_fraction"]==0
    f = a.data.dataset
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(f[axis],fine[axis])
    b = "spatial.xarray_"+method
    result = UnifiedAlgorithmPipeline(reg).compose(case,[A,b],auto_bridge=False)
    out = result.data.dataset
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    expected=dict(min=np.min,max=np.max,mean=np.mean,median=np.median)[method](f[V].values.reshape(4,2,4,2),axis=(1,3))
    np.testing.assert_allclose(out[V],expected,atol=1e-10)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(out[axis],coarse[axis])
    assert out[V].attrs["spatial_semantics"]=="grid_estimate"
    assert out[V].attrs["spatial_statistic"]=="sample_"+method
    assert out[V].attrs["source_spatial_semantics"]=="point_estimate"
    assert out.time.values==CLOCK and out.time.attrs["timezone"]=="UTC" and "time_bounds" not in out
    again = UnifiedAlgorithmPipeline(reg).compose(replace(case,observations=case.observations.assign(
            value=case.observations.value+2)),[A,b],auto_bridge=False).data.dataset
    np.testing.assert_allclose(again[V]-out[V],2.,atol=1e-10)
    gate = reg.get("spatial.regrid.conservative").compatibility(replace(case,sources=(EcoDataBundle(out),)))
    assert not gate.eligible and "cell_mean or flux" in str(gate.reasons)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        xr.testing.assert_identical(reopened,out)


@pytest.mark.parametrize("kind,reason", [("missing_crs","with CRS"),("bad_crs","CRS differs"),
     ("has_payload","geometry-only"),("duplicate","finite unique"),("unknown","geometry-only"),
     ("uses_time","geometry-only"),("paired","geometry-only")])
def test_optional_station_geometry_never_accepts_fabricated_or_ambiguous_approval(kind,reason):
    case,grid,_=fixture()
    if kind=="missing_crs": grid=grid.assign_attrs(crs=None)
    elif kind=="bad_crs": grid=grid.assign_attrs(crs="EPSG:3857")
    elif kind=="has_payload": grid=grid.assign(fake=("lat",np.zeros(8)))
    elif kind=="duplicate": grid=grid.assign_coords(lon=np.repeat(grid.lon.values[0],8))
    elif kind=="unknown": grid="same guess"
    elif kind=="uses_time": grid=grid.assign_coords(time=CLOCK)
    options=dict(case.parameters,**{METPY_TARGET_ROLE:grid})
    if kind=="paired":options["paired_target"]=True
    verdict=platform_registry().get(A).compatibility(replace(case,parameters=options))
    assert not verdict.eligible and reason in ";".join(verdict.reasons)


def test_proposed_parameters_cannot_supply_scoped_station_target():
    case,_,_=fixture()
    with pytest.raises(ValueError, match="Undeclared recommended parameters"):
        UnifiedAlgorithmPipeline(platform_registry()).compose(
            case,[(A,{METPY_TARGET_ROLE:"invented"}),"spatial.xarray_min"],auto_bridge=False)
