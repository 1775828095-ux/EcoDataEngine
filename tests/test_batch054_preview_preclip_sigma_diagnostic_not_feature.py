"""A real nonlinear restriction must not transform stale spread into a feature."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report

VALUE="temperature"
UNC="model_sigma"
CLIP="constraint.declared_range_projection"
STACK="scale.semantic_stack"
DT=np.datetime64("2025-08-13T02:15:00","ns")
A=("A",CLIP,["source:0"],{"target_valid_range":[278.,284.1]})
B=("B",STACK,["A"],{})


def inputs():
    native=(37.12+np.arange(8)*.13,112.08+np.arange(8)*.17)
    newer=tuple(np.linspace(axis[1]+.033,axis[-2]-.044,8) for axis in native)
    y,x=np.indices((8,8))
    data=xr.Dataset({VALUE:(("lat","lon"),276.34+.68*y+.55*x+.13*x*y,
                      dict(units="K",physical_variable="air_temperature",data_kind="continuous",
                           temporal_semantics="instantaneous",spatial_semantics="grid_estimate",
                           uncertainty_variable=UNC,ancillary_variables=UNC)),
                      UNC:(("lat","lon"),.33+.045*y+.055*x,
                           dict(units="K",physical_variable="standard_deviation_of_air_temperature",
                                uncertainty_kind="standard_deviation",uncertainty_for_variable=VALUE,
                                data_kind="continuous",temporal_semantics="instantaneous",spatial_semantics="grid_estimate"))},
                   coords={"lat":native[0],"lon":native[1],"time":DT},
                   attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="native independent temperature model",
                              source_role="simulation",workflow_field_name=VALUE))
    data.time.attrs.update(timezone="UTC",time_basis="UTC")
    humidity=xr.Dataset({"humidity":(("lat","lon"),54.+.42*y+.33*x+.06*x*y,
                           dict(units="%",data_kind="continuous",physical_variable="relative_humidity",
                                temporal_semantics="instantaneous",spatial_semantics="grid_estimate"))},
                 coords={"lat":newer[0],"lon":newer[1],"time":data.time},
                 attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="distinct original humidity model on approved interior grid"))
    c=AlgorithmContext((EcoDataBundle(data),),VALUE,"continuous",tuple(newer[0]),tuple(newer[1]),
                       auxiliaries=(humidity,),model_constraints={"unit":"K"})
    return c,data,humidity


def _read(z,main):
    file,_=artifact(z,"actual-preprojection-quantity-role.nc",main)
    with xr.open_dataset(BytesIO(file[1])) as nc:
        assert nc.time.values==DT
        np.testing.assert_array_equal(nc[main],z[main])
        return nc.load()


def test_masks_only_changed_exactly_linked_input_diagnostic_without_adding_confidence():
    c,data,_=inputs()
    result=run(c,graph(A))
    out=result.data.dataset
    chosen=(data[VALUE]<278.) | (data[VALUE]>284.1)
    assert 0<int(chosen.sum())<data[VALUE].size
    np.testing.assert_array_equal(out[VALUE],data[VALUE].clip(278.,284.1))
    np.testing.assert_array_equal(out[UNC].isnull(),chosen)
    np.testing.assert_array_equal(out[UNC].values[~chosen.values],data[UNC].values[~chosen.values])
    assert data[VALUE].attrs["uncertainty_variable"]==UNC and data[UNC].notnull().all()
    assert "uncertainty_variable" not in out[VALUE].attrs and "ancillary_variables" not in out[VALUE].attrs
    receipt=backend_report(result,CLIP)
    assert receipt["preprojection_sigma_observed_values_masked"]==int(chosen.sum())
    assert receipt["projected_uncertainty_available"] is False
    book=_read(out,VALUE)
    np.testing.assert_array_equal(book[UNC].values,out[UNC].values)
    assert book[UNC].attrs["ecodata_quantity_role"]=="preprojection_standard_deviation_diagnostic"


def test_stack_from_clipped_physical_value_changes_both_actual_named_channels_on_new_geometry():
    c,data,aux=inputs()
    c=replace(c,variable="feature_stack",model_constraints={"output_unit":"1"})
    graph_ab=graph(A,B)
    raw=run(c,graph_ab)
    z=raw.data.dataset
    assert len(z.lat)==len(data.lat) and not np.array_equal(z.lat,data.lat)  # Same shape is not geometry equality.
    assert set(z.feature.values)=={VALUE,"humidity"} and UNC not in z
    assert "uncertainty_variable" not in z[VALUE].attrs
    assert backend_report(raw,STACK)["excluded_preprojection_diagnostics"]==[UNC]
    chosen=data.copy(deep=True);chosen[VALUE].values[2:5,2:5]+=.61
    v=run(replace(c,sources=(EcoDataBundle(chosen),)),graph_ab).data.dataset
    assert float(abs(v[VALUE]-z[VALUE]).max())>.3
    np.testing.assert_array_equal(v.humidity,z.humidity)
    other=aux.copy(deep=True);other.humidity.values[3,4]+=1.28
    co=run(replace(c,auxiliaries=(other,)),graph_ab).data.dataset
    assert float(abs(co.humidity-z.humidity).max())==pytest.approx(1.28)
    np.testing.assert_array_equal(co[VALUE],z[VALUE])
    assert UNC not in _read(z,"feature_stack")


def test_detached_diagnostic_by_itself_cannot_be_promoted_to_a_feature_after_netcdf():
    c,_,_=inputs()
    native=run(c,graph(A)).data.dataset
    f=_read(native,VALUE)[[UNC]].assign_attrs(workflow_field_name=UNC)
    required=replace(c,sources=(EcoDataBundle(f),),variable="feature_stack",model_constraints={"output_unit":"1"})
    with pytest.raises(ValueError,match="Each connected feature source must supply a field on the spatial grid"):
        run(required,graph(("B",STACK,["source:0"],{})))


@pytest.mark.parametrize("bad",["different_quantity","wrong_units"])
def test_wrongly_linked_explicit_sd_is_refused_not_masked_as_the_other_quantity(bad):
    c,data,_=inputs()
    data=data.copy(deep=True)
    if bad=="different_quantity":
        data[UNC].attrs["uncertainty_for_variable"]="different_model_quantity"
    else:
        data[UNC].attrs["units"]="m"
    with pytest.raises(ValueError,match="explicitly linked, same-variable standard deviation"):
        run(replace(c,sources=(EcoDataBundle(data),)),graph(A))


def test_normal_no_sigma_route_stays_supported():
    c,data,_=inputs()
    d=data.drop_vars(UNC).copy(deep=False)
    d[VALUE].attrs={k:v for k,v in d[VALUE].attrs.items() if k not in {"uncertainty_variable","ancillary_variables"}}
    c=replace(c,sources=(EcoDataBundle(d),),variable="feature_stack",model_constraints={"output_unit":"1"})
    z=run(c,graph(A,B)).data.dataset
    assert set(z.feature.values)=={VALUE,"humidity"} and "excluded_preprojection_diagnostics" not in z.attrs
