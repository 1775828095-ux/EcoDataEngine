"""A verified complete in-domain bilinear UTC snapshot does not need cubic fill."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import hour,ctx,pipe,VAR

A='raster_task.spatial.bilinear';B='reconstruction.grid_gap_cubic'

def node(i,k,*ps,**opts):return dict(id=i,algorithm=k,parents=list(ps),parameters=opts)

def run(c,*nodes):return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]['id']),
                                      auto_bridge=False,allow_method_replanning=False)

def test_010_only_live_in_domain_bilinear_known_utc_interval_skips_cubic_gap():
    source=hour(1);c=ctx(source)
    a=node('a',A,'source:0')
    b=node('b',B,'a',grid_gap_recovery=True)
    exact=run(c,a).data.dataset
    assert np.isfinite(exact[VAR]).all() and exact[VAR].dims==('lat','lon')
    np.testing.assert_array_equal(exact.time_bounds.values,source.time_bounds.values[0])
    with pytest.raises(DAGError) as done:run(c,a,b)
    r=done.value.details['no_operation']
    assert done.value.details['kind']=='no_new_information'
    assert r['executed'] is False and r['actual_bounds_preserved'] and r['cells_to_reconstruct']==0
    f,_=artifact(exact,'complete-in-domain-bilinear-utc-hour.nc',VAR)
    with xr.open_dataset(BytesIO(f[1])) as q:
        xr.testing.assert_equal(q[VAR],exact[VAR]);xr.testing.assert_equal(q.time_bounds,exact.time_bounds)
        detached=replace(c,sources=(EcoDataBundle(q.load()),))
    outside=replace(c,target_lat=(source.lat.values.min()-.29,*c.target_lat))
    for cn,nodes in ((outside,(a,b)),(detached,(dict(b,parents=['source:0']),)),
                     (c,(a,dict(b,parameters={'grid_gap_recovery':False})))):
        with pytest.raises(DAGError) as denied:run(cn,*nodes)
        assert denied.value.details.get('kind')!='no_new_information'

