"""Native forward fill does not make an unrelated coarse clock acceptable."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch035_two_source_verified_visible_time import fixture,execute,VAR


def test_028_forward_only_native_hour_recovery_stays_a_visible_donor_not_new_date():
    c,g,t=fixture(True)
    g["nodes"][0]["algorithm"]="baseline.temporal_ffill"
    true=execute(c,g).data.dataset
    assert true["visible_ffill_original_recovered_cells"].sum().item()==1
    assert true["visible_ffill_recovered_anchor_contribution"].sum().item()==2
    assert "recovery_mask" not in true[VAR].attrs and true.time.attrs["timezone"]=="UTC"
    fine,coarse=c.sources
    shift=fine.dataset.copy(deep=True)
    shift[VAR].values[1,2,2]+=2.4
    changed=execute(replace(c,sources=(EcoDataBundle(shift),coarse)),g).data.dataset
    np.testing.assert_allclose((changed[VAR]-true[VAR]).values[:,2,2],[1.68,.84,0.,0.],atol=1.e-9)
    shifted=coarse.dataset.assign_coords(time=coarse.dataset.time.values+np.timedelta64(2,"D"))
    shifted.time.attrs.update(coarse.dataset.time.attrs)
    with pytest.raises(ValueError,match="bracketed by both actual UTC"):
        execute(replace(c,sources=(fine,EcoDataBundle(shifted))),g)
    with xr.open_dataset(BytesIO(true.to_netcdf())) as back:
        xr.testing.assert_equal(back["visible_ffill_recovered_anchor_contribution"],true["visible_ffill_recovered_anchor_contribution"])
