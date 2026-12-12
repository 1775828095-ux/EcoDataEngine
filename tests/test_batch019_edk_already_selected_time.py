"""Only the actual verified same-pressure EDK can report a scalar selection as no-op."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_pressure_level_consumers import P, TIME, ctx, pnode, raw_profile

EDK="fusion.kriging_edk"
SELECT="bridge.select_time"


def freeze():
    coords=np.linspace(.25,1.75,6)
    d=raw_profile().drop_vars(["lat_bounds","lon_bounds"],errors="ignore").interp(lat=coords,lon=coords)
    yy,xx=np.meshgrid(coords,coords,indexing="ij")
    t=4.+1.8*xx+.6*yy+.2*np.sin(xx+2*yy)+.3*xx*yy
    d.x.values[:]=t[None,:,:]+(d.pressure.values[:,None,None]-P)*.05
    ij=np.ix_([0,2,4,5],[0,2,4,5])
    ph=pd.DataFrame(dict(latitude=yy[ij].ravel(),longitude=xx[ij].ravel(),value=t[ij].ravel(),
        station_id=[f"independent-pressure-instrument-{i}" for i in range(16)],unit="1",variable="x",
        qc_flag="VALID",split="train",pressure=P,pressure_unit="hPa",time=pd.Timestamp(TIME)))
    ph.attrs.update(source_id="separate pressure benchmark cohort",source_role="measured",
        crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    return ctx(d,target=tuple(coords),observations=ph), d


def n(name,key,parent,**params):
    return dict(id=name,algorithm=key,parents=[parent],parameters=params)


def run(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def test_only_the_actual_certified_edk_scalar_can_skip_exact_selection():
    c,d=freeze()
    p=pnode(id="p")
    a=n("edk",EDK,"p")
    def last(labels):
        return n("time",SELECT,"edk",timestamps=labels)
    actual=run(c,p,a).data.dataset
    assert actual.time.ndim==0 and actual.time.values==TIME and actual.pressure.item()==P
    (_,payload),_=artifact(actual,"actual-pressure-edk-before-time-selection.nc","x")
    with xr.open_dataset(BytesIO(payload)) as r:
        np.testing.assert_array_equal(r.x,actual.x)
        assert r.time.values==TIME and r.pressure.attrs["units"]=="hPa"
    with pytest.raises(DAGError) as stop:
        run(c,p,a,last([str(TIME)]))
    assert stop.value.details["kind"]=="no_new_information"
    assert stop.value.details["no_operation"]["reason_code"]=="EXACT_SINGLE_UTC_EDK_PRESSURE_SNAPSHOT"
    assert stop.value.details["no_operation"]["executed"] is False
    for desired in ([str(TIME+np.timedelta64(1,"h"))],
                    [str(TIME),str(TIME+np.timedelta64(1,"h"))],[str(TIME)+"Z"]):
        with pytest.raises(DAGError,match="labelled time"):
            run(c,p,a,last(desired))
    ordinary=d.isel(pressure=1,drop=True).drop_vars("pressure",errors="ignore")
    ctl=replace(c,sources=(EcoDataBundle(ordinary),))
    native=n("edk",EDK,"source:0")
    assert "time" not in run(ctl,native).data.dataset.coords
    with pytest.raises(DAGError,match="labelled time"):
        run(ctl,native,last([str(TIME)]))
    forged=replace(c,sources=(EcoDataBundle(actual.assign_attrs(algorithm_id=EDK)),))
    direct=n("time",SELECT,"source:0",timestamps=[str(TIME)])
    with pytest.raises(DAGError,match="labelled time"):
        run(forged,direct)
