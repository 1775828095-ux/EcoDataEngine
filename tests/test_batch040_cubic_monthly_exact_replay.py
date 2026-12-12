"""Actual bounded cubic feeds only the missing gauge days after full earlier months."""
import numpy as np
import pytest
import xarray as xr

import test_batch028_station_grid_cubic_gap as previous

MONTHLY = "fusion.station_grid_monthly_ratio"

def test_monthly_native_cubic_causal_and_independent_older_station(tmp_path,monkeypatch):
    # A known constant ratio across months checks each fitted partition using
    # the previous exact native fixture, including leap-year coverage.
    monkeypatch.setattr(previous,"B",MONTHLY)
    previous.test_true_cubic_gap_is_causal_and_earlier_site_is_independent(tmp_path)


def test_monthly_native_cubic_refuses_partial_month_train_or_improper_grid(tmp_path,monkeypatch):
    monkeypatch.setattr(previous,"B",MONTHLY)
    for fault,reason in [("held","Missing checked earlier"),("site","one verified native model centre"),
                          ("wide-gaps","gapped-plane work budget")]:
        p=tmp_path/fault;p.mkdir()
        previous.test_rejects_altering_actual_grid_roles_or_bounded_scope(p,fault,reason)
    crop_path = tmp_path/"partial"
    previous.edition(crop_path)
    for i in (2,3):
        file=crop_path/f"{i:02}.nc"
        with xr.open_dataset(file) as r:ds=r.isel(time=slice(1,None)).load()
        ds.to_netcdf(file)
    from contextlib import ExitStack
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs
    sc,_=Scanner().scan(crop_path)
    ids=[next(f"D{i}.F{j}" for j,x in enumerate(r["fields"],1) if x["name"]==previous.V)
         for i,r in enumerate(sc["rows"],1)]
    g=dict(nodes=[dict(id="cubic",algorithm=previous.A,parents=[ids[0]],parameters=previous.MODES),
                  dict(id="fit",algorithm=MONTHLY,parents=["cubic"],parameters={})],output="fit")
    row=field_workflow_option(dict(graph=g,variable=previous.V),
           dict(id="partial-earlier-month",field_workflow_protocol=make_field_workflow_protocol(sc,dict(fields=ids),{},{})))
    with pytest.raises(ValueError,match="complete earlier UTC calendar months"),ExitStack() as s:
        c,actual,_=bind_workflow_inputs(sc,row["field_bindings"],row["graph"],s,full=True,
            resources=row.get("resource_bindings"),variable=previous.V,registry=previous.REGISTRY,task_id=row["task"])
        UnifiedAlgorithmPipeline(previous.REGISTRY).run_graph(c,actual,auto_bridge=False,allow_method_replanning=False)
