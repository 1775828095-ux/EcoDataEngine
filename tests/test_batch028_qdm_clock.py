"""Actual QDM corrections at native instants feed exact UTC interpolation."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import physical_grid, pair, calibration, VAR, QDM, RASTER_LINEAR
from test_raster_pchip_scoped_interval import ctx


def test_076_true_instantaneous_qdm_then_strict_utc_interpolation_and_netcdf():
    old=physical_grid("2022-05-01",288,instantaneous=True)
    measure=physical_grid("2022-05-01",288,reference=True,instantaneous=True)
    app=physical_grid("2025-07-01",8,instantaneous=True)
    targets=app.time.values[1:]-np.timedelta64(30,"m")
    p=dict(pair(app,old,measure),raster_target_times=[str(x) for x in targets])
    c=replace(ctx(app),parameters=p)
    Q=calibration(QDM)
    L=("between",RASTER_LINEAR,["bias"],{})
    workflow=graph(Q,L)
    original=run(c,graph(Q)).data.dataset
    result=run(c,workflow).data.dataset
    np.testing.assert_allclose(result[VAR],(original[VAR].values[:-1]+original[VAR].values[1:])/2,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(result.time.values,targets)
    assert result.time.attrs["timezone"]=="UTC" and "time_bounds" not in result
    assert result.attrs["bias_adjustment_applied"]==QDM and result[VAR].attrs["temporal_semantics"]=="instantaneous"
    more=app.copy(deep=True);more[VAR].values[3,2,2]+=.64
    changed=replace(c,sources=(EcoDataBundle(more),))
    changed_fit=run(changed,graph(Q)).data.dataset[VAR].values
    out=run(changed,workflow).data.dataset
    np.testing.assert_allclose(out[VAR],(changed_fit[:-1]+changed_fit[1:])/2,rtol=0,atol=1e-10)
    assert np.abs((out[VAR]-result[VAR]).values[2,2,2])>.1
    bounds_app=physical_grid("2025-07-01",8)
    bad=replace(c,sources=(EcoDataBundle(bounds_app),),parameters=dict(
        pair(bounds_app,physical_grid("2022-05-01",288),physical_grid("2022-05-01",288,reference=True)),
        raster_target_times=p["raster_target_times"]))
    with pytest.raises(ValueError,match="requires actual instantaneous values"):
        run(bad,workflow)
    outside=replace(c,parameters=dict(p,raster_target_times=[str(app.time.values[-1]+np.timedelta64(30,"m"))]))
    with pytest.raises(ValueError,match="finite actual UTC anchors bracketing"):
        run(outside,workflow)
    netcdf(result,VAR)
