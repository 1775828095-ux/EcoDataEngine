"""Non-counting preview: actually bounded live Detail to an approved different area grid."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.raster_reconstruction_task import edges,grid_edges,overlap_weights
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup

def test_true_detail_spherical_overlap_to_really_new_native_area_cells():
    c,d,t=detail_setup()
    q,grid=after_area(c,d,3,4)
    for axis in ("lat","lon"):
        span=edges(grid[axis].values); span[1]+=.008
        grid[axis+"_bounds"]=((axis,"bounds"),np.c_[span[:-1],span[1:]])
        grid[axis].attrs["bounds"]=axis+"_bounds"
    b=("modern_conservative_new_bounded_areas","spatial.regrid.conservative",[A[0]],{})
    native=run(c,graph(A)).data.dataset
    answer=run(q,graph(A,b)).data.dataset
    # Independently derive exact spherical geometric coverage from source
    # and the explicitly approved non-midpoint target bounds.
    source_y=grid_edges(native,"lat"); source_x=grid_edges(native,"lon")
    target_y=grid_edges(grid,"lat");target_x=grid_edges(grid,"lon")
    ly=overlap_weights(source_y,target_y,True);lx=overlap_weights(source_x,target_x)
    correct=np.stack([ly@f@lx.toarray().T for f in native[VAR].values])
    np.testing.assert_allclose(answer[VAR],correct,atol=3e-10,rtol=0)
    np.testing.assert_array_equal(answer.time,t)
    for axis in ("lat","lon"):np.testing.assert_array_equal(answer[axis+"_bounds"],grid[axis+"_bounds"])
    assert answer[VAR].attrs["spatial_semantics"]=="cell_mean"
    assert answer[VAR].attrs["source_role"]=="model_estimate"
    moved=run(change_one(q,d),graph(A,b)).data.dataset
    response=float(abs(moved[VAR]-answer[VAR]).max());assert response>.035
    for wrong in (grid.assign_attrs(split="acceptance"),grid.drop_vars("lat_bounds"),
                  grid.assign_coords(lon=grid.lon+2.)):
        r=replace(q,parameters={**q.parameters,"target_grid":wrong})
        with pytest.raises(ValueError,match="actual|approved|area"):
            run(r,graph(A,b))
    netcdf(answer,VAR)
    log(case=1,unofficial_preview=True,A_numeric_changes_K=response,spherical_area_approved=True,NC=True)
