"""An exported filled model series is still not a clean raw station prior."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.fallback_quantile_prior import FILL_COUNT
from ecodata.desktop.pair_processing import artifact
from test_remediation50_cycle001_series import VAR,A_DAILY,bundle,fallback_context,graph,run


def test_detached_real_fallback_output_cannot_accept_raw_source_fitted_state():
    c,a,b,prior,site=fallback_context()
    live=run(c,graph(a)).data.dataset
    assert live.attrs[FILL_COUNT]==2 and live[VAR].attrs[FILL_COUNT]==2
    file,_=artifact(live,"detached-actually-filled.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as disk:
        source=disk.load()
    assert source.attrs[FILL_COUNT]==2 and source[VAR].attrs[FILL_COUNT]==2
    original=c.sources[0].dataset
    prefit=xr.Dataset(dict(mean_ratio=xr.DataArray(2.1)),attrs=dict(
        calibration_source_id=original.attrs["source_id"],training_end="2023-02-12",unit="mm/day"))
    resumed=replace(c,sources=(bundle(source),),parameters=dict(fitted_state=prefit))
    standalone=("b",A_DAILY,["source:0"],{})
    with pytest.raises(ValueError,match="same-prefix"):
        run(resumed,graph(standalone))
    # The supported live path still fits the actual prior and reads back.
    correct=run(c,graph(a,b)).data.dataset
    expected=source[VAR]*float(prior["training_reference"][VAR].sum())/np.where(
        prior["historical_simulation"][VAR].notnull(),prior["historical_simulation"][VAR],
        prior["historical_fallback_simulation"][VAR]).sum()
    np.testing.assert_allclose(correct[VAR],expected)


def test_standalone_original_modeled_series_still_accepts_qualified_earlier_ratio():
    c,_,_,_,_=fallback_context()
    raw=c.sources[0].dataset.copy(deep=True)
    assert FILL_COUNT not in raw.attrs and FILL_COUNT not in raw[VAR].attrs
    prefit=xr.Dataset(dict(mean_ratio=xr.DataArray(1.3)),attrs=dict(
        calibration_source_id=raw.attrs["source_id"],training_end="2023-02-12",unit="mm/day"))
    scope=replace(c,sources=(bundle(raw),),parameters=dict(fitted_state=prefit))
    corrected=run(scope,graph(("b",A_DAILY,["source:0"],{}))).data.dataset
    np.testing.assert_allclose(corrected[VAR],1.3*raw[VAR])
