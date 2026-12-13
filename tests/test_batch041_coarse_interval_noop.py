"""One true already-projected UTC interval adds no information via two exact continuations."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from test_batch015_coarse_consistency_exact_interval import fixture,V
from test_raster_pchip_scoped_interval import pipe

A='raster_task.coarse_consistency'
B='reconstruction.grid_gap_linear'
C='temporal.raster_nearest'

def op(i,name,*parents,**p):return dict(id=i,algorithm=name,parents=list(parents),parameters=p)
def run(c,*nodes):
 return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]['id']),auto_bridge=False,allow_method_replanning=False)

@pytest.mark.parametrize("successor",[B,C])
def test_actual_coarse_interval_same_targets_no_op_not_a_new_estimate(successor):
 app,r,c,_=fixture(1);r.time_bounds.values[1]=app.time_bounds.values[0,1]
 p={**c.parameters,'grid_gap_recovery':True,'raster_target_times':[str(r.time.values)]}
 c=replace(c,parameters=p)
 a=op('a',A,'source:0');b=op('b',successor,'a')
 source=run(c,a).data.dataset
 ly=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
 lx=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
 np.testing.assert_allclose(ly@source[V].values@lx.toarray().T,r[V],atol=1e-8)
 assert source.time.ndim==0 and source.time.values==r.time.values
 np.testing.assert_array_equal(source.time_bounds,r.time_bounds)
 with pytest.raises(DAGError) as valid:run(c,a,b)
 data=valid.value.details['no_operation']
 assert valid.value.details['kind']=='no_new_information' and data['executed'] is False
 assert valid.value.trace[-1]['status']=='SKIPPED_NO_NEW_INFORMATION'
 assert data['parent_operation']==A
 if successor==C:
  assert data['preserved_original_interval'] and data['retained_values']==16
  for labels in ([str(app.time.values[0]+np.timedelta64(30,'m'))],[str(r.time.values),str(r.time.values)],[str(r.time.values)+'Z']):
   with pytest.raises(DAGError) as not_exact:
    run(replace(c,parameters={**p,'raster_target_times':labels}),a,b)
   assert not_exact.value.details.get('kind')!='no_new_information'
 else:
  assert data['actual_bounds_preserved'] and data['cells_to_reconstruct']==0
  with pytest.raises(DAGError) as no_task:
   run(replace(c,parameters={**p,'grid_gap_recovery':False}),a,b)
  assert no_task.value.details.get('kind')!='no_new_information'
 f,_=artifact(source,'native-coarse-projection-snapshot.nc',V)
 with xr.open_dataset(BytesIO(f[1])) as q:
  xr.testing.assert_equal(q[V],source[V])
  xr.testing.assert_equal(q.time_bounds,source.time_bounds)
  detached=replace(c,sources=(EcoDataBundle(q.load()),))
 with pytest.raises(DAGError) as detached_noop:run(detached,dict(b,parents=['source:0']))
 assert detached_noop.value.details.get('kind')!='no_new_information'
 wrong=r.copy(deep=True);wrong.time_bounds.values[1]+=np.timedelta64(1,'h')
 with pytest.raises(DAGError,match='identical actual temporal bounds'):
  run(replace(c,parameters={**p,'coarse_reference':wrong}),a,b)

