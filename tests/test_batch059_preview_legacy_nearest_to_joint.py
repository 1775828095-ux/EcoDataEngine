"""Unnumbered preview; verify real different approved raster centres and independent fit."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.rf_native_spatial_predictors import PROOF
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log
from test_batch058_actual_native_spatial_rf import TIME,JO,sample

METHOD="raster_task.spatial.nearest"

def scene():
    c,d,o,a,b=sample("spatial.regrid.nearest",JO)
    a=(a[0],METHOD,a[2],a[3])
    return c,d,o,a,b


def test_actual_legacy_nearest_changes_separate_real_rf_temperature_on_new_centres():
    c,d,o,a,b=scene()
    v=c.variable; shape=graph(a,b)
    result=run(c,shape);out=result.data.dataset
    a_res=run(c,graph(a)).data.dataset
    expected=d[v].sel(lat=a_res.lat,lon=a_res.lon,method="nearest")
    np.testing.assert_array_equal(a_res[v],expected)
    parent=backend_report(result,a[1])[PROOF]
    assert parent["producer"]==METHOD and parent["actual_observed_area"] is False
    assert backend_report(result,b[1])["model_feature_parent"]==METHOD
    c2=d.copy(deep=True);c2[v].values[2:6,1:4]+=4.77
    ao=run(replace(c,sources=(EcoDataBundle(c2),)),shape).data.dataset
    o2=o.copy(deep=True);o2.loc[5:13,"value"]+=.63
    bo=run(replace(c,observations=o2),shape).data.dataset
    da,db=float(abs(out[v]-ao[v]).max()),float(abs(out[v]-bo[v]).max())
    assert min(da,db)>.05 and out.time.values==TIME and out[v].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(out,v); log(batch=59,case=42,preview=True,source="actual nearest source indices, not interpolated new measure",
                      A_only_K=da,B_only_K=db,original_UTC=str(out.time.values),NC=True)


@pytest.mark.parametrize("fault",["held_A","held_B","wrong_B_UTC","same_stations","unapproved_receiver","outside","noncentred"])
def test_candidate_refuses_false_scope(fault):
    c,d,o,a,b=scene()
    g=c.parameters["target_grid"]
    if fault=="held_A":d=d.assign_attrs(split="holdout")
    if fault=="held_B":o=o.assign(split="acceptance")
    if fault=="wrong_B_UTC":o=o.assign(time=o.time+pd.Timedelta(minutes=19))
    if fault=="same_stations":o.attrs["source_id"]=d.attrs["source_id"]
    if fault=="unapproved_receiver":g=g.assign_attrs(source_id=d.attrs["source_id"])
    if fault=="outside":
        y=list(g.lat.values);y[0]=float(d.lat.values[0])-.025
        g=g.assign_coords(lat=y)
        c=replace(c,target_lat=tuple(y),auxiliaries=(c.auxiliaries[0].assign_coords(lat=y),))
    if fault=="noncentred":d[c.variable].attrs["spatial_semantics"]="cell_mean"
    c=replace(c,sources=(EcoDataBundle(d),),observations=o,parameters={**c.parameters,"target_grid":g})
    with pytest.raises(ValueError):
        run(c,graph(a,b))
