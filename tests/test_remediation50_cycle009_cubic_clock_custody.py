"""A training-labeled file may still declare independently protected time support."""
from pathlib import Path

import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop import workflow_inputs as inputs
from test_remediation50_cycle009_native_station_covariates import (
    fixture,CASES,V,APP,HIST,LOCK,
)


def _protected_clock_case(path,case,tag):
    fixture(path,case,alt=tag=="held-alias-bounds")
    with xr.open_dataset(path/HIST) as original:
        d=original.load()
    assert d.attrs["split"]=="train"
    if tag=="held-axis":
        d.time.attrs["partition"]="holdout"
    elif tag=="held-alias-bounds":
        d=d.rename({"time_bounds":"real_reporting_intervals"})
        d.time.attrs["bounds"]="real_reporting_intervals"
        d.real_reporting_intervals.attrs["validation_role"]="locked"
    else:
        raise AssertionError(tag)
    d.to_netcdf(path/HIST)
    with xr.open_dataset(path/HIST) as d:
        assert d.attrs["split"]=="train"
        assert d.time.attrs.get("partition")=="holdout" or d.real_reporting_intervals.attrs["validation_role"]=="locked"
    scan,_=Scanner().scan(path)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":[i for name,i in ids.items() if name!=LOCK]},{},{})
    A,B,_=CASES[case]
    nodes=[dict(id="A",algorithm=A,parents=[ids[APP]],parameters={}),
           dict(id="B",algorithm=B,parents=["A"],parameters={})]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="B")),
        dict(id="cubic-chronological-held-clock",field_workflow_protocol=protocol))
    return scan,row


@pytest.mark.parametrize("case,tag",[("09-100","held-axis"),("10-018","held-alias-bounds")])
def test_Held_older_clock_is_refused_before_entering_cubic_payload(case,tag,tmp_path,monkeypatch):
    folder=tmp_path/"independent-complete-earlier-file"
    scan,row=_protected_clock_case(folder,case,tag)
    original=inputs._subset
    reached=[]
    def subset(ds,*args,**kwargs):
        if Path(ds.encoding.get("source","")).name==HIST:
            reached.append(HIST)  # Non-numerical spy; do not materialize/read a large file.
        return original(ds,*args,**kwargs)
    monkeypatch.setattr(inputs,"_subset",subset)
    verify(scan,[row])
    # A train label at the dataset level must not override the axis/bounds.
    assert not row["field_trial_passed"],row["field_trials"][-1]
    assert "reserved for independent evaluation" in row["field_trials"][-1]["failure"]["reason"]
    assert not reached,"older held file reached the payload subset"


@pytest.mark.parametrize("case",["09-100","10-018"])
def test_existing_actual_scoring_phase_never_uses_station_labels_to_refit_cubic(case,tmp_path):
    from contextlib import ExitStack
    from ecodata.algorithms.platform_search import platform_registry

    scan,row,*_=fixture(tmp_path/"actual-scoring-entry",case)
    with ExitStack() as stack:
        with pytest.raises(ValueError,match="正式验收的留出站点记录不能作为补缺输入"):
            inputs.bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,
                resources=row.get("resource_bindings"),variable=V,registry=platform_registry(),sample_phase="acceptance")
