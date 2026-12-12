"""A real coarse projection interval already on its requested UTC label is a no-op."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch015_coarse_consistency_exact_interval import fixture
from test_raster_pchip_scoped_interval import pipe

B="bridge.select_time"


def recipe():
    app,r,ctx,graph=fixture()
    b=dict(id="select",algorithm=B,parents=[graph["output"]],
           parameters={"timestamps":[str(pd.Timestamp(r.time.values))]})
    return app,r,ctx,graph,b


def test_only_registered_coarse_area_product_on_its_exact_label_is_already_selected():
    _,ref,c,g,b=recipe()
    api=pipe()
    direct=api.run_graph(c,g,auto_bridge=False).data.dataset
    assert direct.time.dims==() and direct.aod.attrs["spatial_semantics"]=="cell_mean"
    ly=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
    lx=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
    np.testing.assert_allclose(ly@np.asarray(direct.aod)@lx.toarray().T,ref.aod,atol=1e-6,rtol=0)
    full=dict(nodes=g["nodes"]+[b],output=b["id"])
    with pytest.raises(DAGError) as no_op:
        api.run_graph(c,full,auto_bridge=False,allow_method_replanning=False)
    msg=no_op.value
    assert msg.details["kind"]=="no_new_information"
    receipt=msg.details["no_operation"]
    assert receipt["reason_code"]=="EXACT_SINGLE_UTC_COARSE_CONSISTENCY_SNAPSHOT"
    assert receipt["executed"] is False and receipt["preserved_time_bounds"]
    assert receipt["retained_values"]==16 and msg.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    (_,raw),_=artifact(direct,"true-coarse-constraint-at-verified-label.nc","aod")
    with xr.open_dataset(BytesIO(raw)) as disk:
        np.testing.assert_array_equal(disk.aod,direct.aod)
        np.testing.assert_array_equal(disk.time_bounds,ref.time_bounds)
        fc=replace(c,sources=(EcoDataBundle(disk.load()),))
    # A persisted real product cannot masquerade as the executor's actual
    # current parent; it also need not rerun a selected earlier timestamp.
    only=dict(b,parents=["source:0"])
    with pytest.raises(DAGError,match="labelled time"):
        api.run_graph(fc,dict(nodes=[only],output=only["id"]),auto_bridge=False)
    for times in ([str(pd.Timestamp(ref.time.values)+pd.Timedelta(hours=1))],
                  [str(ref.time.values)]*2,[str(ref.time.values)+"Z"]):
        wrong=dict(b,parameters={"timestamps":times})
        with pytest.raises(DAGError,match="labelled time"):
            api.run_graph(c,dict(nodes=g["nodes"]+[wrong],output=b["id"]),auto_bridge=False)


def test_real_coarse_instant_without_bounds_does_not_unlock_interval_only_noop():
    raw,ref,c,g,b=recipe()
    r=ref.drop_vars("time_bounds")
    r.time.attrs.pop("bounds");r.aod.attrs["temporal_semantics"]="instantaneous"
    native=raw.isel(time=0).drop_vars("time_bounds")
    native.time.attrs.pop("bounds");native.aod.attrs["temporal_semantics"]="instantaneous"
    ctx=replace(c,sources=(EcoDataBundle(native),),parameters={"coarse_reference":r})
    a=dict(g["nodes"][-1],parents=["source:0"])
    api=pipe()
    actual=api.run_graph(ctx,dict(nodes=[a],output=a["id"]),auto_bridge=False).data.dataset
    assert actual.time.values==r.time.values and "time_bounds" not in actual
    with pytest.raises(DAGError,match="labelled time") as blocked:
        api.run_graph(ctx,dict(nodes=[a,b],output=b["id"]),auto_bridge=False)
    assert blocked.value.details["kind"]=="input_contract"
