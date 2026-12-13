"""Companion verified production tests for spatial-scope B45 #034/#053."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_raster_pchip_scoped_interval import ctx,hour,VAR


def test_034_exact_live_complete_idw_is_not_cubic_gap_recovery():
    d=hour(1)
    c=ctx(d)
    a=("A","raster_task.fusion.idw",["source:0"],{})
    b=("B","reconstruction.grid_gap_cubic",["A"],{"grid_gap_recovery":True})
    y=run(c,graph(a)).data.dataset
    assert y[VAR].size==16 and np.isfinite(y[VAR].values).all()
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError) as caught:
        run(c,graph(a,b))
    assert caught.value.trace[-1]["executed"] is False
    assert caught.value.details["no_operation"]["parent_operation"]==a[1]
    with pytest.raises(ValueError) as detached:
        run(replace(c,sources=(EcoDataBundle(y),)),graph(("B",b[1],["source:0"],b[3])))
    assert getattr(detached.value,"details",{}).get("kind")!="no_new_information"
    netcdf(y,VAR)
    print(json.dumps(dict(case=34,verified_same_UTC_interval=True,no_new_value=True,netcdf=True)))


def test_053_actual_interior_linear_donor_then_bounded_nearest():
    d=genuine_spatial_bounds(physical_grid("2025-04-09T07",6,instantaneous=True))
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    d[VAR].attrs["spatial_semantics"]="cell_mean"
    d[VAR].values[2,2,2]=np.nan
    c=ctx(d)
    a=("A","reconstruction.grid_gap_linear",["source:0"],{"grid_gap_recovery":True})
    q=d.time.values[2]+np.timedelta64(17,"m")
    k="raster_successor_target_timestamps"
    b=("B","baseline.temporal_nearest",["A"],{k:[str(q)]})
    am=run(c,graph(a)).data.dataset
    z=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(z[VAR].values[0],am[VAR].values[2])
    assert z.post_spatial_recovered_anchor_contribution.sum().item()==1
    adjusted=d.copy(deep=True)
    adjusted[VAR].values[2,[1,2,2,3],[2,1,3,2]]+=1.45
    w=run(replace(c,sources=(EcoDataBundle(adjusted),)),graph(a,b)).data.dataset
    assert float((w[VAR]-z[VAR]).values[0,2,2])==pytest.approx(1.45)
    wrong=("B",b[1],b[2],{k:[str(d.time.values[0]-np.timedelta64(1,"m"))]})
    with pytest.raises(ValueError):
        run(c,graph(a,wrong))
    edge=d.copy(deep=True);edge[VAR].values[2,0,0]=np.nan
    with pytest.raises(ValueError):
        run(replace(c,sources=(EcoDataBundle(edge),)),graph(a,b))
    netcdf(z,VAR)
    print(json.dumps(dict(case=53,A_only_B_K=1.45,true_same_physical_footprint=True,netcdf=True)))
