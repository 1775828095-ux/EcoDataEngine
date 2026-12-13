"""B40 exact two root routes, execute only with sealed B39 and frozen B40."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,VAR


def _sites(d, shift=0.):
    rows=[]
    for k,t in enumerate(d.time.values):
        for j,(a,b) in enumerate(((1,1),(1,-2),(-2,1),(-2,-2))):
            rows.append(dict(latitude=d.lat.values[a],longitude=d.lon.values[b],
                station_id=f"verified-development-device-{j}",time=pd.Timestamp(t).isoformat()+"Z",
                variable=d[VAR].attrs["physical_variable"],unit="K",qc_flag="VALID",split="train",
                source_role="measured",value=281.5+.61*np.sin(.59*k)+.17*j+shift))
        rows.append(dict(rows[-1],station_id="heldout-never-for-fitting",split="final_test",value=1e6))
    table=table_dataset(pd.DataFrame(rows),crs="EPSG:4326").assign_attrs(
        source_id="genuine-independent-measured-current-controls",source_role="measured",crs="EPSG:4326",
        time_basis="UTC",temporal_semantics="instantaneous",ecodata_resource_role="observations",
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR)
    return checked_observation_parent(table,field_metadata={})


def test_001_live_residual_same_epoch_support_reaches_new_bounded_nearest():
    d=physical_grid("2025-02-14T08",5,instantaneous=True)
    t=d.time.values[0]+np.arange(5)*np.timedelta64(2,"h")
    d=d.assign_coords(time=t);d.time.attrs.update(time_basis="UTC",timezone="UTC")
    # This controlled native grid includes its originally specified fixed cell
    # footprint; it is not inferred by the time operation from its shape.
    for axis in ("lat","lon"):
        centers=d[axis].values
        step=centers[1]-centers[0]
        assert np.allclose(np.diff(centers),step)
        name=axis+"_bounds"
        d[name]=((axis,"axis_bounds"),centers[:,None]+step*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=name
    ob=_sites(d)
    source_targets=t[[1,2,3]]+np.timedelta64(25,"m")
    c=replace(ctx(d),sources=(EcoDataBundle(d),EcoDataBundle(ob)),
              parameters={"raster_target_times":list(map(str,source_targets))})
    a=("A","fusion.residual",["source:0","source:1"],{})
    b=("B","temporal.raster_nearest",["A"],{})
    aa=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[VAR],aa[VAR].values[[1,2,3]],atol=1.e-9,rtol=0)
    np.testing.assert_array_equal(out.time,source_targets)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(out[axis+"_bounds"],d[axis+"_bounds"])
    assert out.time.attrs["timezone"]=="UTC"
    change=d.copy(deep=True);change[VAR].values[2,0,0]+=1.2
    out2=run(replace(c,sources=(EcoDataBundle(change),c.sources[1])),graph(a,b)).data.dataset
    delta=(out2[VAR]-out[VAR]).values
    assert np.argwhere(abs(delta)>1.e-9).tolist()==[[1,0,0]] and delta[1,0,0]==pytest.approx(1.2)
    other=run(replace(c,sources=(c.sources[0],EcoDataBundle(_sites(d,.37)))),graph(a,b)).data.dataset
    np.testing.assert_allclose(other[VAR]-out[VAR],.37,atol=1.e-9,rtol=0)
    out_of_scope=replace(c,parameters={"raster_target_times":[str(t[0]-np.timedelta64(15,"m")),*map(str,source_targets)]})
    with pytest.raises(ValueError):
        run(out_of_scope,graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=1,raw_A_only_one_grid_cell_B_K=1.2,actual_measured_A_support_B_K=.37,netcdf=True)))


def test_076_real_bounded_spatial_recovery_then_temperature_unit_change():
    d=physical_grid("2025-02-21T00",5)
    d[VAR].attrs.update(spatial_semantics="grid_estimate",
                        physical_definition="original hourly complete UTC air temperature means at established grid centres")
    d[VAR].values[2,2,2]=np.nan
    sigma="uncertainty"
    d[sigma]=xr.full_like(d[VAR],.43).assign_attrs(units="K",uncertainty_kind="standard_deviation",uncertainty_for_variable=VAR)
    c=replace(ctx(d),model_constraints={"unit":"K","output_unit":"degC"})
    a=("A","reconstruction.grid_gap_linear",["source:0"],{"grid_gap_recovery":True,"grid_gap_interior_only":True})
    b=("B","units.harmonize",["A"],{"target_unit":"degC"})
    previous=run(ctx(d),graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[VAR],previous[VAR]-273.15,atol=1.e-9,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(out.grid_gap_recovered,previous.grid_gap_recovered)
    assert out.grid_gap_recovered.sum().item()==1 and np.isnan(out[sigma].values[2,2,2])
    assert np.all(out[sigma].values[~out.grid_gap_recovered.values]==.43)
    p=d.copy(deep=True);p[VAR].values[2,1:4,1:4]+=.84
    result=run(replace(c,sources=(EcoDataBundle(p),)),graph(a,b)).data.dataset
    assert float(result[VAR].values[2,2,2]-out[VAR].values[2,2,2])==pytest.approx(.84,abs=1.e-9)
    bad=d.copy(deep=True);bad[VAR].values[2,0,0]=np.nan
    with pytest.raises(ValueError):
        run(replace(c,sources=(EcoDataBundle(bad),)),graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=76,A_finite_same_UTC_original_spatial_donor_shift_B_C=.84,new_recovery_count=1,netcdf=True)))
