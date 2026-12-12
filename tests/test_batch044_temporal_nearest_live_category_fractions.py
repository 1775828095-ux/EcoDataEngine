"""B44 #1: copy the entire genuine class composition from one verified UTC donor."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from test_batch042_category_fractions_raster_nonnegative_noop import A,V,ctx,run

B="temporal.raster_nearest"
DONOR="category_fraction_original_donor_time"


def test_fractions_nearest_actual_vector_label_and_independent_control():
    c=ctx()
    raw=c.sources[0].dataset
    times=raw.time.values
    wanted=times[:3]+np.timedelta64(18,"h")
    a=dict(id="native_classes",algorithm=A,parents=["source:0"],parameters={})
    b=dict(id="kept_composition_at_query_dates",algorithm=B,parents=[a["id"]],parameters={})
    c=replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,wanted))})
    original=run(c,a).data.dataset
    out=run(c,a,b).data.dataset
    np.testing.assert_array_equal(out.time,wanted)
    np.testing.assert_array_equal(out[DONOR],times[1:])
    np.testing.assert_array_equal(out[V],original[V].values[:,1:])
    np.testing.assert_allclose(out[V].sum("category"),1.,rtol=0,atol=1e-9)
    alt=raw.copy(deep=True);alt[V].values[2,:2,:2]=4.
    edited=run(replace(c,sources=(EcoDataBundle(alt),)),a,b).data.dataset
    delta=(edited[V]-out[V]).values
    assert np.any(abs(delta)>.05)
    assert np.unique(np.argwhere(abs(delta)>1e-10)[:,1]).tolist()==[1]
    np.testing.assert_array_equal(np.unique(np.argwhere(abs(delta)>1e-10)[:,2:],axis=0),[[0,0]])
    with xr.open_dataset(BytesIO(out.to_netcdf())) as dec:
        np.testing.assert_array_equal(out[V],dec[V])
        np.testing.assert_array_equal(dec[DONOR],times[1:])
    with pytest.raises(ValueError,match="bracketed by real"):
        run(replace(c,parameters={**c.parameters,"raster_target_times":[str(times[-1]+np.timedelta64(2,"D"))]}),a,b)
    clipped=replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,times))})
    with pytest.raises(ValueError) as err:
        run(clipped,a,b)
    assert failure_feedback(err.value)["no_operation"]["reason_code"]=="CATEGORY_FRACTIONS_ALREADY_AT_EXACT_UTC_LABELS"
    # Copied attributes do not substitute for a trusted executed recipe.
    with pytest.raises(ValueError):
        run(replace(c,sources=(EcoDataBundle(original),),semantic_type="continuous"),dict(b,parents=["source:0"]))
