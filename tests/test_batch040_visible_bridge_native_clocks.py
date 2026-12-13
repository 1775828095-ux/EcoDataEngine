"""Actual selected/model-point clocks with independent coarse positive and negative controls."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_two_source_verified_visible_time import fixture
from test_raster_pchip_scoped_interval import VAR


@pytest.mark.parametrize("bridge",["bridge.select_time","bridge.points_to_grid"])
def test_actual_bridged_fine_donors_require_coarse_native_brackets(bridge):
    context,_,clock=fixture(False)
    wanted=clock[[0,2,4,5]]+np.timedelta64(30,"m")
    fine,coarse=context.sources
    params={"raster_target_times":list(map(str,wanted))}
    if bridge=="bridge.select_time":
        selected=fine.dataset.time.values[[0,2,3]]
        prefix=[("bridge",bridge,["source:0"],{"timestamps":list(map(str,selected))})]
        wanted_origin=bridge
    else:
        f=fine.dataset
        lat,lon=np.meshgrid(f.lat.values[1:-1],f.lon.values[1:-1],indexing="ij")
        survey=xr.Dataset(coords=dict(point=np.arange(lat.size),lat=("point",lat.ravel()),lon=("point",lon.ravel())),
            attrs=dict(crs="EPSG:4326",source_id="surveyed-support-without-measurements",source_role="surveyed_geometry"))
        context=replace(context,sources=(fine,coarse,EcoDataBundle(survey)))
        params.update(points_lat=lat.ravel().tolist(),points_lon=lon.ravel().tolist())
        prefix=[("sample","bridge.grid_to_points",["source:0","source:2"],{"method":"linear"}),
                ("bridge",bridge,["sample"],{"method":"linear"})]
        wanted_origin=bridge
    c=replace(context,parameters=params)
    v=("transport","fusion.visible_anchor_residual",["bridge","source:1"],dict(fine_index=0,residual_strength=.7))
    g=graph(*prefix,v)
    audited=run(c,g)
    o=audited.data.dataset
    receipt=next(span for span in audited.report["trace"] if span["operation"]=="fusion.visible_anchor_residual")
    substantive=next(x["metadata"]["report"] for x in receipt["outputs"].values() if "report" in x["metadata"])
    assert substantive["verified_actual_utc_overlap_without_extrapolation"]
    assert substantive["verified_bridge_fine_origin"]==wanted_origin
    assert len(substantive["fine_target_donor_utc"])==len(wanted)
    assert len(substantive["coarse_reference_donor_utc"])>=len(wanted)
    assert o.time.attrs["timezone"]=="UTC"
    np.testing.assert_array_equal(o.time,wanted)
    if bridge=="bridge.points_to_grid":
        assert substantive["coarse_only_unsampled_fine_centres"]>0
    moved=fine.dataset.copy(deep=True);moved[VAR].values[2,2,2]+=1.6
    actual=run(replace(c,sources=(EcoDataBundle(moved),*c.sources[1:])),g).data.dataset
    assert float(abs(actual[VAR]-o[VAR]).max())>.1
    coarse_only=coarse.dataset.copy(deep=True);coarse_only[VAR].values+=1.4
    later=run(replace(c,sources=(c.sources[0],EcoDataBundle(coarse_only),*c.sources[2:])),g).data.dataset
    assert float((later[VAR]-o[VAR]).min())>.3
    shifted=coarse.dataset.assign_coords(time=coarse.dataset.time.values+np.timedelta64(2,"D"))
    shifted.time.attrs.update(coarse.dataset.time.attrs)
    with pytest.raises(ValueError,match="real UTC brackets"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(shifted),*c.sources[2:])),g)
    netcdf(o,VAR)
