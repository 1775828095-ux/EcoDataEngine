"""Finite live MetPy and bilinear rasters never gain values from a second gap pass."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch040_spatial_snapshot_noop import make, node, runner
from test_raster_pchip_scoped_interval import hour,ctx,VAR

PROBES=[('raster_task.spatial.bilinear','reconstruction.grid_gap_nearest'),
    ('station.metpy_natural_neighbor','reconstruction.grid_gap_cubic'),
    ('station.metpy_cressman','reconstruction.grid_gap_cubic')]

@pytest.mark.parametrize('A,B',PROBES)
def test_true_complete_raster_skips_without_scientific_relabel_or_detached_proof(A,B):
    bilinear=A.startswith('raster_task.')
    native=hour(1)
    c=ctx(native) if bilinear else make(False)
    if A.endswith('cressman'):
        c=replace(c,parameters={**c.parameters,'search_radius':380000.,'minimum_neighbors':3})
    a,b=node('a',A,'source:0'),node('b',B,'a',grid_gap_recovery=True)
    out=runner(c,a).data.dataset
    assert out.time.ndim==0 and np.isfinite(out[VAR]).all()
    if bilinear:
        expected=RegularGridInterpolator((native.lat,native.lon),native[VAR].values[0])(
                        np.stack(np.meshgrid(c.target_lat,c.target_lon,indexing='ij'),axis=-1))
        np.testing.assert_allclose(out[VAR],expected,atol=1.e-8)
        np.testing.assert_array_equal(out.time_bounds,native.time_bounds.values[0])
    else:
        assert out[VAR].attrs['spatial_semantics']=='point_estimate'
    with pytest.raises(DAGError) as retained:runner(c,a,b)
    cls=retained.value.details
    assert cls['kind']=='no_new_information'
    assert retained.value.trace[-1]['status']=='SKIPPED_NO_NEW_INFORMATION'
    receipt=cls['no_operation']
    assert receipt['executed'] is False and receipt['cells_to_reconstruct']==0
    assert receipt['actual_bounds_preserved'] is bilinear
    f,_=artifact(out,'real-origin-raster.nc',VAR)
    with xr.open_dataset(BytesIO(f[1])) as file:
        xr.testing.assert_equal(file[VAR],out[VAR])
        d=replace(c,sources=(EcoDataBundle(file.load()),))
    with pytest.raises(DAGError) as detached:runner(d,dict(b,parents=['source:0']))
    assert detached.value.details['kind']!='no_new_information'
    if bilinear:
        worse=replace(c,target_lat=(float(native.lat.values[0]-.23),*c.target_lat))
    else:
        # UTC mismatch or a true unsupported value cannot attest positive coverage.
        worse=replace(c,observations=c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=4)))
    with pytest.raises(DAGError) as invalid:runner(worse,a,b)
    assert invalid.value.details['kind']!='no_new_information'

