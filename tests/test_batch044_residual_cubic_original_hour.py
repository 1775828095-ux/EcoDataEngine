"""Only original native holes in live independent measured residuals can use bounded hourly cubic."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from ecodata.io.structures import table_dataset
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from test_batch040_residual_nearest_gap_units import ctx,VAR

A=("A","fusion.residual",["source:0","source:1"],{})
B=("B","reconstruction.grid_gap_cubic",["A"],dict(grid_gap_recovery=True,grid_gap_interior_only=True))


def gauges(d, shift=0.):
    data=[]
    for i,t in enumerate(d.time.values):
        for j,(row,col) in enumerate(((0,0),(0,4),(4,0),(4,4))):
            data.append(dict(latitude=d.lat.values[row],longitude=d.lon.values[col],
                station_id=f"independent-observed-control-{j}",time=pd.Timestamp(t).isoformat()+"Z",
                unit="K",variable="air_temperature",source_role="measured",qc_flag="VALID",split="train",
                value=283.+.29*j+.24*np.sin(.41*i)+shift))
        data.append(dict(data[-1],station_id="protected-record",split="final_test",value=9e4))
    ds=table_dataset(pd.DataFrame(data),crs="EPSG:4326").assign_attrs(
       source_id="separate-independent-temperature-observations",source_role="measured",time_basis="UTC",temporal_semantics="instantaneous",
       ecodata_resource_role="observations",ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR)
    return checked_observation_parent(ds,field_metadata={})


def test_true_hourly_residual_native_interior_cubic_only_uses_genuine_surroundings():
    d=physical_grid("2025-06-05T01:00",5,instantaneous=True)
    d[VAR].values[2,2,2]=np.nan
    obs=gauges(d)
    c=replace(ctx(d),sources=(EcoDataBundle(d),EcoDataBundle(obs)))
    published=run(c,graph(A)).data.dataset
    y=run(c,graph(A,B))
    corrected=y.data.dataset
    assert np.isnan(published[VAR].values[2,2,2])
    assert corrected.grid_gap_recovered.sum().item()==1 and corrected.grid_gap_recovered.values[2,2,2]
    assert corrected[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    assert any(x["outputs"]["field"]["metadata"]["report"]["verified_hourly_residual_original_interior_gaps"]
               for x in y.report["trace"] if x["operation"]==B[1])
    perturb=d.copy(deep=True)
    perturb[VAR].values[2,1:4,1:4]+=.78
    mod=run(replace(c,sources=(EcoDataBundle(perturb),EcoDataBundle(obs))),graph(A,B)).data.dataset
    assert float(abs(mod[VAR]-corrected[VAR]).max())>.5
    other=run(replace(c,sources=(EcoDataBundle(d),EcoDataBundle(gauges(d,.49)))),graph(A,B)).data.dataset
    np.testing.assert_allclose((other[VAR]-corrected[VAR]).values[2,2,2],.49,atol=1.e-8)
    np.testing.assert_array_equal(corrected.time,d.time)
    netcdf(corrected,VAR)
    bad=d.copy(deep=True);bad[VAR].values[4,5,2]=np.nan
    with pytest.raises(ValueError,match="isolated gaps"):
        run(replace(c,sources=(EcoDataBundle(bad),EcoDataBundle(obs))),graph(A,B))
    detached=(B[0],B[1],["source:0"],B[3])
    with pytest.raises(ValueError,match="regular daily"):
        run(replace(c,sources=(EcoDataBundle(published),)),graph(detached))
