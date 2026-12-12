"""App and prior must each use independent per-native uncertainty on the real two-source grid."""
import numpy as np
import pandas as pd
import pytest

from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

from test_workflow_station_grid_pairs import _out, _write

A = "fusion.uncertainty_weighted"
IDENTITIES = ["original-mesoscale-grid", "independent-optical-grid"]
TARGET = "collocated-independent-rain-gauge"


def files(folder, *, perturb=0., fault=None):
    folder.mkdir()
    expected = []
    gauges = []
    for historical, start, n in [(False, "2024-01-01", 36), (True, "2022-01-01", 365)]:
        kind = "earlier" if historical else "current"
        t = pd.date_range(start, periods=n)
        k = np.arange(n)
        y, x = np.indices((3, 3))
        truth = (5.2 + .08 * (k % 9) + .61 * np.cos(.7*k))[:,None,None] + .12*y + .07*x
        rng = np.random.default_rng(249 if historical else 815)
        native, sigma = [], []
        for i,identity in enumerate(IDENTITIES):
            std = .17 + .078*i + .011*y + .007*x
            sigma.append(np.std(std*rng.standard_normal((46,3,3)),axis=0,ddof=1))
            native.append(truth + std*rng.normal(size=truth.shape) + (0. if historical or i else perturb))
            name = f"{kind}-model-{i}.nc"
            declared_role = "historical_simulation" if historical else None
            d = _write(folder,name,identity,start,n,role=declared_role,link=identity,values=native[-1])
            d.attrs["source_role"] = "model_estimate"
            if not (historical and i == 1 and fault == "missing_sigma"):
                d["uncertainty"]=(d.precip.dims,np.broadcast_to(sigma[-1],truth.shape),dict(
                    units="mm/day",uncertainty_kind="standard_deviation",uncertainty_for_variable="precip",
                    ecodata_resource_for=identity,ecodata_resource_provenance="independent_calibration",
                    calibration_end="2021-08-23" if historical else "2023-12-03"))
                if historical and i == 1:
                    if fault == "borrowed_application_sigma":
                        d.uncertainty.attrs["calibration_end"]="2023-12-03"
                    if fault == "wrong_provenance":
                        d.uncertainty.attrs["ecodata_resource_for"]=IDENTITIES[0]
                    if fault == "protected_sigma":
                        d.uncertainty.attrs["split"]="holdout"
            d.to_netcdf(folder/name,mode="w")
        p,q=1/sigma[0]**2,1/sigma[1]**2
        expected.append(((p*native[0]+q*native[1])/(p+q))[:,1,1])
        g = truth[:,1,1]*(1.21+.018*t.month.to_numpy()) + .059*rng.normal(size=n)
        gauges.append(_write(folder,f"{kind}-gauge.nc",TARGET,start,n,station=True,
            role="training_reference" if historical else "observations",
            link=TARGET if historical else IDENTITIES[0],holes=() if historical else (7,15,30),values=g[:,None,None]))
    scan,_=Scanner().scan(folder)
    ids={row["name"]:next(f"D{i}.F{j}" for j,field in enumerate(row["fields"],1) if field["name"]=="precip")
         for i,row in enumerate(scan["rows"],1)}
    return scan,ids,expected,gauges


def run(folder, method, *, change=0., fault=None, verify=False):
    scan,ids,expected,gauges=files(folder,perturb=change,fault=fault)
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    n1,n2=ids["current-model-0.nc"],ids["current-model-1.nc"]
    n3=ids["current-gauge.nc"]
    g=dict(nodes=[
        dict(id="A",algorithm=A,parents=[n1,n2],parameters={}),
        dict(id="B",algorithm="fusion.station_grid_"+method,parents=["A",n3],parameters={})],output="B")
    row=field_workflow_option(dict(graph=g,variable="precip"),dict(id="native-weight-test",field_workflow_protocol=protocol))
    product,report=_out(scan,row,verified=verify)
    ar,hr=expected
    gauge,prior=gauges
    current,obs_prior=(q.precip.values[:,0,0] for q in gauges)
    known=np.isfinite(current)
    pmonth=pd.DatetimeIndex(prior.time.values).month.to_numpy()
    month=pd.DatetimeIndex(gauge.time.values).month.to_numpy()
    ratios=obs_prior.sum()/hr.sum() if method=="ratio" else np.array([
        obs_prior[pmonth==m].sum()/hr[pmonth==m].sum() for m in range(1,13)])[month-1]
    np.testing.assert_allclose(product.precip.values[:,0,0],np.where(known,current,ar*ratios),atol=1e-12)
    np.testing.assert_array_equal(product.precip.values[:,0,0][known],current[known])
    np.testing.assert_array_equal(product.time_bounds,gauge.time_bounds)
    final=next(r["outputs"]["field"]["metadata"]["report"] for r in report["trace"]
               if r["operation"]=="fusion.station_grid_"+method)
    evidence=final["historical_replay"]
    assert final["filled"]==3 and evidence["operations"]==[A]
    assert evidence["application_labels_used_for_fitting"] is False
    pair=evidence["native_inverse_variance"]
    assert pair["application_sigma_reused"] is False
    assert pair["earlier"]["finite_cells_verified"]==365*9 and len(pair["earlier"]["sources"])==2
    assert all(source["calibration_end"].startswith("2021") for source in pair["earlier"]["sources"])
    return product.precip.values[:,0,0],known


@pytest.mark.parametrize("method", ["ratio","monthly_ratio"])
def test_two_independent_native_histories_replay_and_deliver_station_gaps(tmp_path,method):
    before,good=run(tmp_path/"base",method,verify=True)
    after,_=run(tmp_path/"perturbed",method,change=.66)
    np.testing.assert_array_equal(before[good],after[good])
    assert (after[~good]-before[~good]>.19).all()


@pytest.mark.parametrize("fault,error", [
    ("missing_sigma","historical needs independently calibrated native standard deviation"),
    ("borrowed_application_sigma","historical native uncertainty calibration must predate"),
    ("wrong_provenance","historical needs independently calibrated native standard deviation"),
    ("protected_sigma","Held-out data cannot provide workflow uncertainty"),
])
def test_historical_native_contract_stays_closed(tmp_path,fault,error):
    with pytest.raises(ValueError,match=error):
        run(tmp_path/"bad","monthly_ratio",fault=fault)
