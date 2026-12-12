"""Following a real input recovery, new temporal labels retain original lineage separately."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup


@pytest.mark.parametrize("b",["linear","nearest"])
def test_real_recovery_and_detail_before_new_UTC_keeps_a_properly_separate_mask(b):
    c,d,t=detail_setup()
    d=d.copy(deep=True)
    d[VAR].values[2,2,2]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),c.sources[1]))
    a=("native_real_hourly","baseline.temporal_linear",["source:0"],{})
    detail=(A[0],A[1],[a[0],"source:1"],A[3])
    follow=("B","temporal.raster_"+b,["detail"],{})
    wanted=[t[1]+np.timedelta64(21,"m"),t[2]+np.timedelta64(24,"m"),t[4]+np.timedelta64(30,"m")]
    basis=run(c,graph(a,detail)).data.dataset
    q=replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,wanted))})
    out=run(q,graph(a,detail,follow)).data.dataset
    feature=out[VAR].attrs["native_temporal_recovery_provenance"]
    source=basis[feature]
    assert out[feature].dims==("detail_recovery_source_time","recovery_source_lat","recovery_source_lon")
    np.testing.assert_array_equal(out.detail_recovery_source_time,t)
    np.testing.assert_array_equal(out[feature],source)
    np.testing.assert_array_equal(np.argwhere(out[feature].values),[[2,2,2]])
    np.testing.assert_array_equal(out.time,wanted)
    assert "recovery_mask" not in out[VAR].attrs
    with xr.open_dataset(BytesIO(artifact(out,f"native-mask-separate-from-{b}-UTC.nc",VAR)[0][1])) as reopened:
        np.testing.assert_array_equal(reopened[feature],source)
        np.testing.assert_array_equal(reopened.detail_recovery_source_time,t)
        np.testing.assert_array_equal(reopened.time,wanted)
    log(follow=b,actual_original_A_repair_cells=1,actual_new_B_query_dates=3,separate_native_provenance=True,netcdf=True)
