"""Two separate actual UTC axes, with no future raw donor on forward fill."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch037_physical_two_utc_axes import native,runner,ctx,VAR


def test_ffill_requires_original_nearest_donor_not_just_the_intermediate_label():
    x=native(7);t=x.time.values
    middle=t[1:6]+np.timedelta64(17,"m")
    q=middle[2]+np.timedelta64(13,"m")
    c=replace(ctx(x),parameters={"raster_target_times":list(map(str,middle))})
    a=dict(id="A",algorithm="temporal.raster_nearest",parents=["source:0"],parameters={})
    p="raster_successor_target_timestamps"
    b=dict(id="B",algorithm="baseline.temporal_ffill",parents=["A"],parameters={p:[str(q)]})
    out=runner(c,a,b)
    np.testing.assert_array_equal(out[VAR].values[0],x[VAR].values[3])
    perturb=x.copy(deep=True);perturb[VAR].values[3,2,2]+=1.57;perturb[VAR].values[4,2,2]+=88.
    z=runner(replace(c,sources=(EcoDataBundle(perturb),)),a,b)
    qd=(z[VAR]-out[VAR]).values[0]
    np.testing.assert_allclose(qd[2,2],1.57)
    assert np.count_nonzero(abs(qd)>1e-10)==1
    f,_=artifact(out,"actual-nested-ffill-clock.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as re:
        np.testing.assert_array_equal(re.baseline_ffill_anchor_time,[middle[2]])
        np.testing.assert_array_equal(re.baseline_ffill_original_utc_donor,[t[3]])
    future=t[1:6]+np.timedelta64(47,"m")
    wrong=replace(c,parameters={"raster_target_times":list(map(str,future))})
    with pytest.raises(DAGError,match="no later than"):
        runner(wrong,a,dict(b,parameters={p:[str(future[2]+np.timedelta64(5,"m"))]}))
    with pytest.raises(DAGError,match="bracketed"):
        runner(c,a,dict(b,parameters={p:[str(middle[0]-np.timedelta64(1,"h"))]}))
    with pytest.raises(DAGError) as same:
        runner(c,a,dict(b,parameters={p:list(map(str,middle))}))
    assert same.value.trace[-1]["executed"] is False
