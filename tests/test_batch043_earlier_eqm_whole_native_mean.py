"""Verified EQM states supply true new complete-hour statistics only."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid,pair,calibration,VAR
from test_raster_pchip_scoped_interval import ctx


def test_actual_prior_eqm_means_to_6h_not_finer_and_no_future_training():
    raw=physical_grid("2025-07-01",12)
    prior=physical_grid("2022-07-01",48)
    obs=physical_grid("2022-07-01",48,reference=True)
    c=replace(ctx(raw),parameters=pair(raw,prior,obs))
    a=calibration();b=("whole_intervals","temporal.semantic",["bias"],{"target_time_frequency":"6h"})
    actual=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[VAR],actual[VAR].values.reshape(2,6,6,6).mean(axis=1),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,np.c_[raw.time.values[::6],raw.time_bounds.values[5::6,1]])
    sig=raw.copy(deep=True);sig[VAR].values[7,2,3]+=.84
    edited=run(replace(c,sources=(EcoDataBundle(sig),)),graph(a,b)).data.dataset
    diff=(edited[VAR]-out[VAR]).values
    assert np.argwhere(np.abs(diff)>1e-10).tolist()==[[1,2,3]]
    assert diff[1,2,3]>.13
    actual_changed=run(replace(c,sources=(EcoDataBundle(sig),)),graph(a)).data.dataset
    np.testing.assert_allclose(diff[1,2,3],(actual_changed[VAR]-actual[VAR]).values[7,2,3]/6.,rtol=0,atol=1e-9)
    netcdf(out,VAR)
    for frequency in ("30min","90min"):
        with pytest.raises(ValueError,match="subdivid|subdivision"):
            run(c,graph(a,(*b[:3],{"target_time_frequency":frequency})))
    late=physical_grid("2026-07-01",48);lateobs=physical_grid("2026-07-01",48,reference=True)
    lateparams={"historical_simulation":late[VAR].assign_attrs(split="train"),
                "training_reference":lateobs[VAR].assign_attrs(split="train"),"calibration_source_id":raw.attrs["source_id"]}
    with pytest.raises(ValueError,match="training must end strictly before"):
        run(replace(c,parameters=lateparams),graph(a,b))
