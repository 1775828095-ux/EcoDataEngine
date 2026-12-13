import numpy as np
from ecodata.algorithms.platform_search import platform_registry
from test_batch033_two_independent_residual_cohorts import arrange


def test_registered_residual_outside_nan_mask_policy_matches_actual_kernel():
    from dataclasses import replace
    c,_,_=arrange()
    f=platform_registry().get("fusion.residual")
    a=f.run(replace(c,parameters=dict(c.parameters,outside_hull="nan"))).data.dataset
    b=f.run(replace(c,parameters=dict(c.parameters,outside_hull="mask"))).data.dataset
    np.testing.assert_equal(a[c.variable].values,b[c.variable].values)
    assert 0<int(a[c.variable].isnull().sum())<a[c.variable].size
