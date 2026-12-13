"""True live 875 hPa brackets from MetPy plus a separately verified 87500 Pa peer."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_reconstruction_area_estimand import timed_grid,DATES

V="temperature"
AXES=(tuple(np.linspace(30.12,31.38,6)),tuple(np.linspace(110.13,111.37,6)))
A=dict(id="metpy",algorithm="vertical.metpy",parents=["source:0"],parameters={"vertical_coordinate":"pressure","target_levels":[875.]})
B=dict(id="residual",algorithm="fusion.visible_anchor_residual",parents=["metpy","source:1"],
       parameters={"fine_index":0,"residual_strength":.8})


def trial(variant="valid"):
    f=timed_grid(np.linspace(30.,31.5,8),np.linspace(110.,111.5,8),"native-fine-model-pressure-profile",(0,2))
    coarse=timed_grid(np.linspace(29.85,31.65,4),np.linspace(109.85,111.65,4),"independent-coarse-same-pressure",(0,1,2))
    for d in (f,coarse):
        d.time.attrs.update(time_basis="UTC",timezone="UTC")
        d.attrs.update(time_basis="UTC",source_role="model_estimate")
        d[V].attrs.update(temporal_semantics="instantaneous",time_basis="UTC",spatial_semantics="grid_estimate",
            physical_definition="temperature at a stated pressure surface",physical_variable="air_temperature")
    labels=np.array([1000.,900.,800.])
    z=f[V].values[:,None]+(labels[None,:,None,None]-875.)*.023+.31
    f=f.assign_coords(pressure=xr.DataArray(labels,dims="pressure",attrs={"standard_name":"air_pressure","units":"hPa"}))
    f[V]=(("time","pressure","lat","lon"),z,dict(f[V].attrs))
    coarse=coarse.assign_coords(air_pressure=xr.DataArray(85000. if variant=="wrong_level" else 87500.,
                                attrs={"standard_name":"air_pressure","units":"Pa"}))
    if variant=="duplicate":
        coarse.attrs["source_id"]=f.attrs["source_id"].upper()
    if variant=="holdout":
        coarse.attrs["split"]="test"
    if variant=="clock":
        coarse.time.attrs["timezone"]="Europe/Rome"
    if variant=="coarse_time":
        coarse=coarse.isel(time=[1,2])
    return AlgorithmContext((EcoDataBundle(f),EcoDataBundle(coarse)),V,"continuous",*AXES,
                            parameters={"raster_target_times":[str(t) for t in DATES]},model_constraints={"unit":"K"})


def run(c,*ns):
    r=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(ns),output=ns[-1]["id"]),
        auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return r.data.dataset


def test_native_selected_pressure_and_separate_exact_utc_peer_feed_real_anchored_values():
    c=trial();real=run(c,A)
    full=run(c,A,B)
    peer=c.sources[1].dataset[V].drop_vars("air_pressure")
    plane=real[V].isel(pressure=0,drop=True)
    coarse=peer.interp(lat=plane.lat,lon=plane.lon)
    formula=(coarse+.8*(plane-coarse.sel(time=plane.time)).interp(time=DATES.values))
    np.testing.assert_allclose(full[V],formula.interp(lat=np.array(AXES[0]),lon=np.array(AXES[1])),rtol=0,atol=1e-9)
    assert full.pressure.dims==() and full.pressure.item()==875. and full.pressure.attrs["units"]=="hPa"
    assert full.time.attrs["timezone"]=="UTC" and "time_bounds" not in full
    f2=c.sources[0].dataset.copy(deep=True);f2[V].values[0,1,3,3]+=1.7
    alt=run(replace(c,sources=(EcoDataBundle(f2),c.sources[1])),A,B)
    np.testing.assert_allclose(abs(alt[V]-full[V]).max(("lat","lon")),[.85706112,.42853056,0.],rtol=0,atol=1e-8)
    file,_,_=export_dataset_as(full,"checked_pressure_875_hPa","NetCDF",V)
    with xr.open_dataset(BytesIO(file)) as recovered:
        xr.testing.assert_equal(recovered[V],full[V])
        assert recovered.time.attrs["timezone"]=="UTC" and recovered.pressure.item()==875.


@pytest.mark.parametrize("variant,reason",[
    ("wrong_level","same actual pressure"),
    ("duplicate","independent geographic sources"),
    ("holdout","Protected scoring fields"),
    ("clock","actual UTC instantaneous support"),
    ("coarse_time","actual UTC instantaneous support"),
])
def test_no_wrong_peer_or_fabricated_anchors(variant,reason):
    with pytest.raises(DAGError,match=reason):
        run(trial(variant),A,B)


def test_detached_pressure_import_is_not_live_metpy_execution_evidence():
    c=trial(); actual=run(c,A)
    file,_,_=export_dataset_as(actual,"saved_metpy_is_not_a_live_receipt","NetCDF",V)
    with xr.open_dataset(BytesIO(file)) as dt:
        with pytest.raises(DAGError,match="actual local MetPy execution receipt"):
            run(replace(c,sources=(EcoDataBundle(dt.load()),c.sources[1])),dict(B,parents=["source:0","source:1"]))
