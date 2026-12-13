from hashlib import sha256
from io import BytesIO
import json,os
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_c12_recovered_area_fusion import assets,V,MASK,MODEL
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_remediation50_cycle010_exact_historical_boundaries import typed_a

ROUTES=[("12-068","bias.xsdba_qdm","fusion.station_grid_monthly_ratio"),
        ("12-083","bias.xsdba_eqm","fusion.station_grid_monthly_ratio")]

def run_scene(root,d,method,consumer,*,bypass=False,negative=False):
    root.mkdir()
    for k,ds in d.items():
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2000-01-01"
        ds.to_netcdf(root/k)
    scan,_=Scanner().scan(root)
    ids={r["name"]:next(f"D{i}.F{j}" for j,x in enumerate(r["fields"],1) if x["name"]==V)
        for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":[x for k,x in ids.items() if k!="LOCK.nc"]},{},{})
    first=dict(id="A",algorithm=method,parents=[ids["A.nc"]],
               parameters={} if method=="bias.xsdba_scaling" else {"nquantiles":10})
    second=dict(id="B",algorithm=consumer,parents=[ids["A.nc"] if bypass else "A",ids["P.nc"]],parameters={})
    row=field_workflow_option(dict(graph=dict(nodes=[second] if bypass else [first,second],output="B")),
             dict(id="C13-independent-area-and-point",field_workflow_protocol=protocol))
    frozen=sha256((root/"LOCK.nc").read_bytes()).hexdigest()
    verify(scan,[row])
    if negative:
        assert not row["field_trial_passed"],row["field_trials"];return row["field_trials"][-1]
    assert row["field_trial_passed"],row["field_trials"]
    actual=selected_result(scan,row);proof,=actual["original_report"];assert proof["output_read_back"]
    with xr.open_dataset(BytesIO(actual["files"][0][1])) as n:
        field=n[V].values[:,0,0].copy()
        prior=d["P.nc"][V].values[:,0,0]; good=np.isfinite(prior)
        np.testing.assert_array_equal(field[good],prior[good])
        np.testing.assert_array_equal(n.time_bounds,d["P.nc"].time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(n[V+"__recovered"]),MASK)
    assert sha256((root/"LOCK.nc").read_bytes()).hexdigest()==frozen
    return field

def expected(inputs,method,consumer):
    app,old,point,prev,m,r=[inputs[k] for k in ("A.nc","H.nc","P.nc","HP.nc","M.nc","O.nc")]
    c=AlgorithmContext((EcoDataBundle(app),),V,"continuous",parameters=dict(nquantiles=10,adjustment_kind="+",
        calibration_source_id=MODEL,historical_simulation=m[V].assign_attrs(split="train"),training_reference=r[V].assign_attrs(split="train")))
    site={k:float(point[k].item()) for k in ("lat","lon")}
    now,old=(typed_a(c,q,method)[V].sel(**site,method="nearest").values for q in (app,old))
    y=prev[V].values[:,0,0]
    if consumer=="fusion.station_grid_affine":return np.polyval(np.polyfit(old,y,1),now)
    month=lambda d: pd.DatetimeIndex(d.time_bounds.values[:,0]).month.to_numpy()
    historical=month(prev); current=month(point)
    factors=np.array([y[historical==k].sum()/old[historical==k].sum() for k in range(1,13)])
    return now*factors[current-1]

@pytest.mark.parametrize("variant",[0,1])
@pytest.mark.parametrize("identifier,first,last",ROUTES)
def test_actual_independent_areal_adjustment_retained_point_and_two_older_roles(tmp_path,variant,identifier,first,last):
    f=lambda name,**kw:assets(tmp_path/name,variant,first,**kw)
    clean=f("inputs")
    if os.getenv("C13_SEALED")=="1":
        print(json.dumps(dict(original_id=identifier,variant=variant,sealed_refused=run_scene(tmp_path/"old",clean,first,last,negative=True)),default=str));return
    a=f("changed-A-inputs",da=1.3); b=f("changed-B-inputs",db=.76)
    value=run_scene(tmp_path/"clean",clean,first,last)
    np.testing.assert_allclose(value[MASK],expected(clean,first,last)[MASK],rtol=0,atol=3e-9)
    aa=run_scene(tmp_path/"only-A",a,first,last)
    bb=run_scene(tmp_path/"only-B",b,first,last)
    no_a=run_scene(tmp_path/"without-A",clean,first,last,bypass=True)
    no_a_change=run_scene(tmp_path/"without-A-modified-independent",a,first,last,bypass=True)
    np.testing.assert_array_equal(no_a,no_a_change)
    for q in (aa,bb):np.testing.assert_array_equal(np.flatnonzero(abs(q-value)>1e-9),MASK)
    da,db,delta=[float(np.max(abs(q-value))) for q in (aa,bb,no_a)]
    # A material numerical influence is necessary, but accuracy is not inferred.
    assert min(da,db,delta)>1e-7,(da,db,delta)
    for bad in ("held","same-id","wrong-area","overlap"):
        run_scene(tmp_path/("fault-"+bad),f("asset-"+bad,bad=bad),first,last,negative=True)
    print(json.dumps(dict(original_id=identifier,variant=variant,A_only=da,B_only=db,bypass=delta,netcdf=True,desktop=True)))
