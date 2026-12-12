"""Real pressure may be passed through; only a regional same-level true hole is repaired."""
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import CloughTocher2DInterpolator
from pyproj import Transformer
from ecodata.algorithms.dag import DAGError
from ecodata.desktop.format_export import export_dataset_as
from test_batch029_single_pressure_timed_linear_gap import scene,graph as base,execute,VAR


def graph(*,targets=(875.,),detached=False):
    g=base(targets=targets,detached=detached)
    g['nodes'][-1]['algorithm']='reconstruction.grid_gap_cubic'
    return g


def test_067_real_cubic_recovery_at_a_verified_metpy_model_pressure():
    raw=scene()
    source=execute(raw,base(full=False)).data.dataset
    shape=source[VAR].isel(pressure=0,drop=True)
    original=shape.values
    result=execute(raw,graph()).data.dataset
    hole=np.isnan(original)
    assert np.argwhere(hole).tolist()==[[1,3,3]] and result.pressure.values==875.
    np.testing.assert_array_equal(result.grid_gap_recovered,hole)
    np.testing.assert_array_equal(result[VAR].values[~hole],original[~hole])
    xf,yf=Transformer.from_crs('EPSG:4326','EPSG:32649',always_xy=True).transform(*np.meshgrid(raw.lon,raw.lat))
    xy=np.column_stack([xf.ravel(),yf.ravel()]);known=~hole[1].ravel()
    oracle=CloughTocher2DInterpolator(xy[known],original[1].ravel()[known])(xy[~known])[0]
    assert result[VAR].values[1,3,3]==pytest.approx(oracle,abs=1e-9)
    change=raw.copy(deep=True)
    for i,j in ((3,2),(3,4),(2,3),(4,3)):
        change[VAR].values[1,1,i,j]+=1.2
    altered=execute(change,graph()).data.dataset
    moved=float(altered[VAR].values[1,3,3]-result[VAR].values[1,3,3]);assert moved>.3
    np.testing.assert_array_equal(altered[VAR].values[[0,2]],result[VAR].values[[0,2]])
    np.testing.assert_array_equal(result.time_bounds,raw.time_bounds)
    f,_,_=export_dataset_as(result,'verified-pressure-cubic.nc','NetCDF',VAR)
    with xr.open_dataset(BytesIO(f)) as reopen:
        xr.testing.assert_equal(reopen[VAR],result[VAR]);xr.testing.assert_equal(reopen.time_bounds,result.time_bounds)
        assert reopen.pressure.attrs['units']=='hPa'
    bad=raw.copy(deep=True);bad[VAR].values[1,1,0,0]=np.nan
    for data,recipe,word in [(bad,graph(),'isolated real interior'),(raw,graph(targets=(825.,875.)),'selected physical pressure'),
                              (source,graph(detached=True),'actual single-level'),(scene(wrong_clock=True),graph(),'physical UTC')]:
        with pytest.raises(DAGError,match=word):
            execute(data,recipe)
    print(json.dumps(dict(case=67, true_A_donor_changes_B_original_gap_K=moved, actual_pressure_hPa=875.,
                          pressure_and_time_unchanged=True, verified_NC=True)))
