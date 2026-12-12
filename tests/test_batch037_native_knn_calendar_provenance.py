from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import pipe


def test_actual_hourly_knn_then_daily_bridge_then_xclim_keeps_real_earlier_scoped_lineage():
    var="temperature"
    h=np.timedelta64(1,"h")
    first=np.datetime64("2025-06-02T00:00","ns")
    def original(start,val,identity):
        time=start+np.arange(len(val))*h
        physical=dict(units="K",physical_variable="air_temperature",physical_definition="Native 1h ground air temperature mean",
                      temporal_semantics="interval_mean",data_kind="continuous",spatial_semantics="point")
        d=xr.Dataset({var:("time",val,physical),"time_bounds":(("time","edge"),np.column_stack((time,time+h)))},
            coords=dict(time=time,lat=35.1,lon=112.4),
            attrs=dict(source_id=identity,station_id="true-unique-site",source_role="measured",split="train",crs="EPSG:4326",time_basis="UTC"))
        d.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        return d
    current=274.+np.arange(144)*.04; current[27]=np.nan
    d=original(first,current,"new-same-original-site-remained-with-gap")
    prior=original(first-120*24*h,280.+.03*np.arange(336)+.17*np.sin(np.arange(336)*.33),"separate-prior-calibration")
    c=AlgorithmContext((EcoDataBundle(d),),var,"continuous",model_constraints={"unit":"K"},
        parameters={"allow_training":True,"verified_station_target":station_target_from_dataset(prior,var),
                    "prior_resources":{"training_reference":prior}})
    a=dict(id="A",algorithm="baseline.temporal_calendar_knn",parents=["source:0"],parameters={})
    sem=dict(id="D",algorithm="temporal.semantic_resample",parents=["A"],parameters={"target_time_frequency":"1D"})
    b=dict(id="B",algorithm="temporal.xclim_statistics",parents=["D"],parameters={
        "target_frequency":"3D","statistic":"mean","temporal_semantics":"interval_mean","ape_complete_periods":True})
    def run(c,*nodes):
        return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    out=run(c,a,sem,b)
    before=run(c,a)
    np.testing.assert_allclose(out[var],before[var].values.reshape(2,72).mean(axis=1))
    prior2=prior.copy(deep=True);prior2[var].values+=1.44
    newer=run(replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":prior2})),a,sem,b)
    np.testing.assert_allclose(newer[var]-out[var],[.02,0.],atol=1e-10)
    saved,_,_=export_dataset_as(out,"daily-support-from-real-KNN-estimate","NetCDF",var)
    with xr.open_dataset(BytesIO(saved)) as read:
        np.testing.assert_array_equal(read.calendar_knn_input_hour_bounds,d.time_bounds)
        np.testing.assert_array_equal(read.calendar_knn_contributing_recovered_day_count,[1,0])
        assert read.calendar_knn_original_hour_recovery[27].item()
        assert "recovery_mask" not in read[var].attrs
    with pytest.raises(DAGError,match="Only contiguous daily"):
        run(c,a,dict(b,parents=["A"]))
