"""A real selected pressure plane needs matching independent vertical support."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_pressure_level_consumers import raw_profile

V="temperature"; P=875.; DOM=(.43,.78,1.12,1.55)
A=("A","vertical.metpy",["source:0"],{"target_levels":[P],"vertical_coordinate":"pressure"})
MID=("approved","raster_task.spatial.xarray_cubic",["A"],{})
B=("B","scale.semantic_stack",["approved"],{})


def setup():
    raw=raw_profile().rename({"x":V}).assign_attrs(workflow_field_name=V)
    raw[V].values[:]+=277.
    raw[V].attrs.update(physical_variable="air_temperature",units="K",temporal_semantics="instantaneous",data_kind="continuous")
    pts={"lat":list(DOM),"lon":list(DOM)}
    resolved=xr.Dataset(coords=pts,attrs=dict(crs="EPSG:4326",source_id="distinct actual approved output geometry"))
    dims=("lat","lon");y,x=np.indices((len(DOM),len(DOM)))
    humid=xr.Dataset({"humidity":(dims,62.1+.71*y+.49*x+.025*y*x,
           dict(units="%",physical_variable="relative_humidity",data_kind="continuous",
                spatial_semantics="grid_estimate",temporal_semantics="instantaneous",time_basis="UTC"))},
        coords={**pts,"pressure":xr.DataArray(P,attrs=dict(standard_name="air_pressure",units="hPa")),"time":raw.time},
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent original weather at explicitly declared 875hPa"))
    from ecodata.algorithms.contracts import AlgorithmContext

    c=AlgorithmContext((EcoDataBundle(raw),),"feature_stack","continuous",DOM,DOM,
                       auxiliaries=(humid,),parameters={"raster_cubic_target_grid":resolved,"cubic_target_grid":resolved},
                       model_constraints={"output_unit":"1"})
    return c,raw,humid


def test_selected_actual_875hPa_supported_values_in_new_grid_stack_and_static_not_pressure_matched():
    c,raw,aux=setup()
    elev=xr.Dataset({"terrain_elevation":(("lat","lon"),18.+3.1*np.indices(aux.humidity.shape)[0],
              dict(units="m",physical_variable="surface_altitude",data_kind="continuous",
                   spatial_semantics="grid_estimate",temporal_semantics="static"))},
        coords={"lat":aux.lat.values,"lon":aux.lon.values},attrs=dict(crs="EPSG:4326",source_id="separate surveyed static terrain"))
    c=replace(c,auxiliaries=(aux,elev))
    response=run(c,graph(A,MID,B));out=response.data.dataset
    receipt=backend_report(response,B[1])["verified_common_physical_pressure"]
    assert receipt["value"]==P and receipt["unit"]=="hPa"
    assert set(receipt["matched_physical_channels"])=={V,"humidity"}
    assert receipt["static_not_pressure_matched"]==["terrain_elevation"]
    assert out.terrain_elevation.attrs["vertical_support"].startswith("static feature")
    moved=raw.copy(deep=True);moved[V].values[1,1,1]+=1.18
    out2=run(replace(c,sources=(EcoDataBundle(moved),)),graph(A,MID,B)).data.dataset
    assert float(abs(out2[V]-out[V]).max())>.15
    assert float(abs(out2.feature_stack-out.feature_stack).max())>.01
    np.testing.assert_array_equal(out.humidity,out2.humidity)
    np.testing.assert_array_equal(out.terrain_elevation,out2.terrain_elevation)
    f,_=artifact(out,"same-actual-875-hPa-and-separate-static-feature.nc","feature_stack")
    with xr.open_dataset(BytesIO(f[1])) as nc:
        assert nc.pressure.item()==P and nc.pressure.attrs["units"]=="hPa"
        np.testing.assert_array_equal(nc.feature_stack,out.feature_stack)
        np.testing.assert_array_equal(nc.time,out.time)
        assert "not measured" in nc.terrain_elevation.attrs["vertical_support"]


@pytest.mark.parametrize("fault",["same_numeric_pa","surface_unknown","same_numeric_m","different_hpa","held","different_UTC","undeclared_as_static","static_with_vertical_support"])
def test_pressure_not_assumed_from_nominal_number_geometry_or_surface_feature(fault):
    c,raw,aux=setup()
    if fault=="same_numeric_pa":aux.pressure.attrs["units"]="Pa"
    elif fault=="same_numeric_m":aux.pressure.attrs["units"]="m"
    elif fault=="different_hpa":aux=aux.assign_coords(pressure=xr.DataArray(902.,attrs=dict(aux.pressure.attrs)))
    elif fault=="surface_unknown":aux=aux.drop_vars("pressure")
    elif fault=="held":aux.attrs["split"]="holdout"
    elif fault=="different_UTC":aux=aux.assign_coords(time=xr.DataArray(aux.time.values+np.timedelta64(23,"m"),attrs=dict(aux.time.attrs)))
    elif fault=="undeclared_as_static":aux=aux.drop_vars(["time","pressure"])
    elif fault=="static_with_vertical_support":aux.humidity.attrs["temporal_semantics"]="static"
    with pytest.raises(ValueError,match="Pressure feature stack|explicit unbounded pressure"):
        run(replace(c,auxiliaries=(aux,)),graph(A,MID,B))
