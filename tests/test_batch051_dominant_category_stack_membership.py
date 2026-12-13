"""A dominant-category code remains membership, not original area coverage."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.exceptions import SemanticError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import GridRegridder, RegridConfig
from test_batch021_history_output_directions import graph,run


def inputs(delta=False):
    z=np.datetime64("2025-07-19T11:20","ns")
    e=30.+np.arange(9)*.03
    f=110.+np.arange(9)*.03
    yy,xx=np.indices((8,8))
    values=np.where((yy+xx)<6,1,np.where(yy>xx+1,4,8))
    if delta:
        # Same new strict mode, distinct from the 3:1 raw coverage (not a tie).
        values[0,0:2]=4
        values[1,0]=4
    d=xr.Dataset({"cover":(("lat","lon"), values,
           dict(units="1",data_kind="categorical",spatial_semantics="cell_category",
                physical_variable="land_cover_classification",flag_values=np.array([1,4,8],dtype="i2"),
                flag_meanings="water grass trees", temporal_semantics="instantaneous",time_basis="UTC"))},
           coords={"lat":(e[:-1]+e[1:])/2,"lon":(f[:-1]+f[1:])/2,"time":z},
           attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="original classified land cover",workflow_field_name="cover"))
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    lat=(e[::2][:-1]+e[::2][1:])/2
    lon=(f[::2][:-1]+f[::2][1:])/2
    a,b=np.indices((4,4))
    h=xr.Dataset({"humidity":(("lat","lon"),41.+.28*a+.37*b+.01*a*b,
       dict(units="%",data_kind="continuous",physical_variable="relative_humidity",spatial_semantics="grid_estimate",
            temporal_semantics="instantaneous",time_basis="UTC"))},coords={"lat":lat,"lon":lon,"time":z},
       attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="distinct original humidity"))
    return AlgorithmContext((EcoDataBundle(d),),"feature_stack","categorical",tuple(lat),tuple(lon),
       auxiliaries=(h,),model_constraints={"output_unit":"1"},parameters={"spatial_semantics":"cell_category"})


A=("A","spatial.xarray_most_common",["source:0"],{})
B=("B","scale.semantic_stack",["A"],{})


def test_actual_modal_category_one_hot_changes_numeric_feature_but_is_not_areal():
    c=inputs()
    p=run(c,graph(A,B)).data.dataset
    q=run(inputs(True),graph(A,B)).data.dataset
    water, grass="cover__fraction_1","cover__fraction_4"
    assert p[water].values[0,0]==1 and q[water].values[0,0]==0
    assert q[grass].values[0,0]==1 and p[grass].values[0,0]==0
    assert float(abs(p.feature_stack-q.feature_stack).max())>.1
    np.testing.assert_array_equal(p.humidity,q.humidity)
    raw, _=artifact(q,"mode-indicator-is-not-area.nc","feature_stack")
    with xr.open_dataset(BytesIO(raw[1])) as disk:
        np.testing.assert_array_equal(disk.feature_stack,q.feature_stack)
        np.testing.assert_array_equal(disk.time,q.time)
        for name in (water,grass):
            np.testing.assert_array_equal(disk[name],q[name])
            assert disk[name].attrs["spatial_semantics"]=="category_membership_indicator"
            assert disk[name].attrs["units"]=="1"
            candidate=EcoDataBundle(disk[[name]])
            with pytest.raises(SemanticError,match="requires cell_mean or flux"):
                GridRegridder(RegridConfig("conservative",tuple(disk.lat.values),tuple(disk.lon.values),name)).validate_input(candidate)


def test_truly_original_unaggregated_category_indicator_is_not_relabelled():
    c=inputs()
    src=c.sources[0].dataset
    y,x=np.indices(src.cover.shape)
    met=xr.Dataset({"humidity":(("lat","lon"),39.+1.13*y+.71*x+.06*x*y,dict(c.auxiliaries[0].humidity.attrs))},
                   coords={"lat":src.lat,"lon":src.lon,"time":src.time},
                   attrs={**c.auxiliaries[0].attrs,"source_id":"independent original fine-grid humidity"})
    q=replace(c,target_lat=tuple(src.lat.values),target_lon=tuple(src.lon.values),auxiliaries=(met,))
    z=run(q,graph(("B","scale.semantic_stack",["source:0"],{}))).data.dataset
    assert z.cover__fraction_1.attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_array_equal(z.cover__fraction_1,src.cover==1)
