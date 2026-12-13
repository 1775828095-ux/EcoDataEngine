"""Only real live single-level MetPy field may feed this time-local gap recovery."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import hour, ctx, VAR

A="vertical.metpy";B="reconstruction.grid_gap_linear"


def scene(wrong_clock=False):
    d=hour(3)
    base=d[VAR].values
    pressure=np.asarray([1000.,900.,800.])
    z=np.repeat(base[:,None],3,axis=1)+(pressure[None,:,None,None]-875)*.024
    z[1,1,3,3]=np.nan
    orig=dict(d[VAR].attrs)
    d=d.assign_coords(pressure=xr.DataArray(pressure,dims="pressure",
        attrs={"units":"hPa","standard_name":"air_pressure","positive":"down","axis":"Z"}))
    d[VAR]=(("time","pressure","lat","lon"),z,orig)
    if wrong_clock:d.time.attrs["timezone"]="Asia/Shanghai"
    return d


def graph(targets=(875.,), full=True, detached=False):
    first=dict(id='pressure',algorithm=A,parents=['source:0'],parameters=dict(vertical_coordinate='pressure',target_levels=list(targets)))
    then=dict(id='gap',algorithm=B,parents=['source:0' if detached else 'pressure'],
        parameters={'grid_gap_recovery':True,'grid_gap_interior_only':True})
    return dict(nodes=[then] if detached else [first,then] if full else [first],
                output='gap' if (full or detached) else 'pressure')


def execute(d,g):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx(d),g,auto_bridge=False,allow_method_replanning=False)


def test_a_single_real_pressure_with_three_real_utc_times_retains_pressure_and_bounds():
    d=scene();a=execute(d,graph(full=False)).data.dataset
    f=np.isfinite(a[VAR].isel(pressure=0).values)
    assert np.argwhere(~f).tolist()==[[1,3,3]]
    r=execute(d,graph())
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    b=r.data.dataset
    assert b[VAR].dims==("time","lat","lon") and b.pressure.dims==() and b.pressure.item()==875.
    assert b.pressure.attrs["units"]=="hPa" and b.time.attrs["timezone"]=="UTC"
    np.testing.assert_array_equal(b.time_bounds,d.time_bounds)
    assert np.isfinite(b[VAR]).all()
    np.testing.assert_array_equal(b[VAR].values[f],a[VAR].isel(pressure=0).values[f])
    d2=d.copy(deep=True);d2[VAR].values[1,1]+=1.
    alt=execute(d2,graph()).data.dataset
    assert float((alt[VAR]-b[VAR]).values[1,3,3])==pytest.approx(.75,abs=1e-9)
    raw,_,_=export_dataset_as(b,"verified_actual_pressure_scope","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as opened:
        xr.testing.assert_equal(opened[VAR],b[VAR])
        xr.testing.assert_equal(opened.time_bounds,b.time_bounds)
        assert opened.pressure.item()==875. and opened.pressure.attrs['units']=="hPa"


def test_multiple_pressure_or_wrong_time_declaration_or_detached_file_cannot_supply_receipt():
    with pytest.raises(DAGError,match="one explicitly selected physical pressure"):
        execute(scene(),graph(targets=(875.,925.)))
    with pytest.raises(DAGError,match="physical UTC"):
        execute(scene(wrong_clock=True),graph())
    src=execute(scene(),graph(full=False)).data.dataset
    raw,_,_=export_dataset_as(src,"independent_export_does_not_claim_live_receipt","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as detached:
        with pytest.raises(DAGError,match="actual single-level MetPy execution receipt"):
            execute(detached.load(),graph(detached=True))
