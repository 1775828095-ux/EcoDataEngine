"""Optional exact cubic station affine replay fixture, Batch15 #83."""
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop import field_workflows
from test_batch009_station_affine_history import VAR,SIM,REG,LAT,LON,GEO,assembled,fixture,runtime
from test_batch010_station_ratio_and_daily_scaling import configure_desktop

CUBIC="spatial.xarray_cubic"


def test_83_real_cubic_support_replays_both_periods_with_retained_site_model(tmp_path):
    app,hist,gauge,_=fixture()
    for model in (app,hist):
        y,x=np.meshgrid(model.lat.values-30.4,model.lon.values-110.4,indexing="ij")
        i=np.arange(model.sizes["time"])
        model[VAR].values[:]+=(y**3-.62*x**3+.4*x*y)*(1.5+.4*np.sin(i*.25))[:,None,None]
    def expected(ds):
        return ds[VAR].interp(lat=LAT[1],lon=LON[1],method="cubic").values
    slope,offset=np.polyfit(expected(hist),gauge[VAR].values[:,0,0],1)
    assert slope>0 and offset>0
    p=UnifiedAlgorithmPipeline(REG)
    graph=assembled(CUBIC)
    base=p.run_graph(runtime(app,gauge,hist),graph,auto_bridge=False).data.dataset
    np.testing.assert_allclose(base[VAR].values[:,0,0],slope*expected(app)+offset,rtol=0,atol=1e-10)
    assert base[VAR].attrs["spatial_semantics"]=="point_estimate"
    wrong_global=GEO.assign_coords(lat=np.asarray(LAT)+.005)
    computed=p.run_graph(runtime(app,gauge,hist,cubic_target_grid=GEO,target_grid=wrong_global),graph,
                         auto_bridge=False)
    np.testing.assert_allclose(computed.data.dataset[VAR],base[VAR],rtol=0,atol=1e-11)
    proof=computed.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[CUBIC,"bridge.station_series"] and proof["training_records"]==70
    assert proof["station_point_pair"]["no_extrapolation"]
    modified=app.copy(deep=True);modified[VAR].values[7,3,3]+=2.5
    altered=p.run_graph(runtime(modified,gauge,hist),graph,auto_bridge=False).data.dataset
    d=(altered[VAR]-base[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]>.9
    np.testing.assert_allclose(d,slope*(expected(modified)-expected(app)),rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge),
                      assembled(CUBIC,replay=False,with_bridge=False),geometry=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"], row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as ds:
        np.testing.assert_allclose(ds[VAR],base[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(ds.time_bounds.values,app.time_bounds.values)


@pytest.mark.parametrize("problem,reason",[
    ("outside","extrapolate|finite"),("incomplete_earlier","finite"),
    ("wrong_site","same station|coordinates"),("wrong_consumer","approved|reviewed"),
    ("monthly_incomplete_earlier_year", "complete earlier UTC calendar year"),
])
def test_83_cubic_station_replay_rejects_unproven_support(problem,reason):
    app,hist,gauge,_=fixture()
    kwargs={};graph=assembled(CUBIC)
    if problem=="outside":
        kwargs["cubic_target_grid"]=GEO.assign_coords(lat=[29.91, LAT[1], LAT[2]])
    if problem=="incomplete_earlier":
        hist[VAR].values[8,3,3]=np.nan
    if problem=="wrong_site":
        kwargs["verified_station_target"]=runtime(app,gauge).parameters["verified_station_target"]
        gauge=gauge.assign_coords(lon=gauge.lon+.008)
    if problem=="wrong_consumer":
        # The cubic daily-station bridge does not support an arbitrary quantile correction.
        graph["nodes"][-1]["algorithm"]="bias.xsdba_dqm"
    if problem=="monthly_incomplete_earlier_year":
        # Exact monthly replay is supported only with a complete earlier UTC calendar year.
        graph["nodes"][-1]["algorithm"]="bias.prior_series_monthly_ratio"
    with pytest.raises(ValueError,match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(runtime(app,gauge,hist,**kwargs),graph,auto_bridge=False)
