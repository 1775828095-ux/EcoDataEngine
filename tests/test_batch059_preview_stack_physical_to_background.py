"""Preview the explicitly named physical PM stack channel, not the z-score tensor."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T

A=("actual_stack","scale.semantic_stack",["source:0","source:1"],{})
S=("physical","units.harmonize",[A[0]],{"target_unit":"ug/m^3"})
B=("real_B","fusion.station_rf_background",[S[0]],{})

def scene():
    c,d,o,_,_=rf()
    d=d.copy(deep=True)
    d[V].values[:]*=.001
    d[V].attrs.update(units="mg/m^3",physical_variable="surface_mass_concentration_pm25",
                     source_role="model_estimate",spatial_semantics="grid_estimate")
    d.attrs.update(source_role="model_estimate",source_id="native PM concentration model member")
    for axis in ("lat","lon"):
        d[axis].attrs.update(units="degrees_north" if axis=="lat" else "degrees_east")
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    j,k=np.indices(d[V].shape)
    q=xr.Dataset({"named_wind":(("lat","lon"),2.31+.61*j+.13*k+.046*k*j,
                dict(units="m/s",physical_variable="wind_speed",source_role="forecast",temporal_semantics="instantaneous",
                     spatial_semantics="grid_estimate",data_kind="continuous"))},
                 coords=dict(time=d.time,lat=d.lat,lon=d.lon),
                 attrs=dict(source_id="second original wind forecast member",crs="EPSG:4326",source_role="forecast",time_basis="UTC"))
    o=o.copy(deep=True)
    o["variable"]="surface_mass_concentration_pm25";o["unit"]="ug/m^3"
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(q)),observations=o,auxiliaries=(),
              model_constraints={"unit":"mg/m^3","output_unit":"ug/m^3"},parameters={"observation_crs":"EPSG:4326"})
    return c,d,q,o


def test_real_named_pm_not_other_channels_or_normalized_stack_drives_forest():
    c,d,q,o=scene()
    flow=graph(A,S,B);result=run(c,flow);z=result.data.dataset
    r=backend_report(result,B[1])
    assert r["actual_verified_named_stack_pm_channel"] is True
    cf=run(c,graph(A,S)).data.dataset
    np.testing.assert_allclose(cf[V].values,d[V].values*1000.,rtol=1e-12,atol=1e-12)
    x=d.copy(deep=True);x[V].values[1:4,2:5]+=.0042
    first=run(replace(c,sources=(EcoDataBundle(x),c.sources[1])),flow).data.dataset
    raw=o.copy(deep=True);raw.loc[5:8,"value"]+=.74
    second=run(replace(c,observations=raw),flow).data.dataset
    other=q.copy(deep=True);other.named_wind.values[1:3,3:]+=2.13
    unused=run(replace(c,sources=(c.sources[0],EcoDataBundle(other))),flow).data.dataset
    np.testing.assert_array_equal(unused[V],z[V])
    da,db=float(abs(first[V]-z[V]).max()),float(abs(second[V]-z[V]).max())
    assert min(da,db)>.08 and z[V].attrs["units"]=="ug/m^3"
    np.testing.assert_array_equal(z.time.values,d.time.values)
    netcdf(z,V)
    log(batch=59,case=46,preview=True,A_only_pm=da,independent_B_only_pm=db,unused_other_feature_B=0.0,NC=True)


@pytest.mark.parametrize("fault",["held_raw","held_second","wrong_second_UTC","wrong_B_UTC","held_B",
                                   "alias_B_first","alias_B_second","normalized_as_physical","duplicated_raw_variable"])
def test_named_stack_routes_do_not_reuse_original_contributors_or_scoring_rows(fault):
    c,d,q,o=scene()
    if fault=="held_raw":d=d.assign_attrs(split="test")
    if fault=="held_second":q=q.assign_attrs(partition="holdout")
    if fault=="wrong_second_UTC":q=q.assign_coords(time=q.time+np.timedelta64(17,"m"))
    if fault=="wrong_B_UTC":o=o.assign(time=o.time+pd.Timedelta(minutes=17))
    if fault=="held_B":o=o.assign(split="holdout")
    if fault in {"alias_B_first","alias_B_second"}:o.attrs["source_id"]=(d if fault.endswith("first") else q).attrs["source_id"]
    if fault=="normalized_as_physical":c=replace(c,variable="feature_stack",semantic_type="multidimensional_array")
    if fault=="duplicated_raw_variable":q=q.assign({V:d[V].copy(deep=True)})
    with pytest.raises(ValueError):
        run(replace(c,sources=(EcoDataBundle(d),EcoDataBundle(q)),observations=o),graph(A,S,B))
