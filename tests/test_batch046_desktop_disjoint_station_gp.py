"""Actual ordinary Scanner/Verify/Selected for uniquely labeled independent GP roles."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.io.structures import table_dataset
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import make_field_workflow_protocol, field_workflow_option
from ecodata.desktop.field_workflows import verify, selected_result
from test_batch046_independent_station_gp import setup, METHODS, V, T, RESOURCE


def proposal(folder,a,*,changeA=0.,changeB=0.,fault=None):
    folder.mkdir(); b='fusion.gp_residual';c,d,first,second,_,_=setup(a)
    d=d.copy(deep=True);d.attrs.update(source_id='actual-scan-root-pm-model-geometry')
    d.to_netcdf(folder/'a-primary.nc')
    m=first.copy(deep=True);m.loc[12,"value"]+=changeA
    y=second.copy(deep=True);y.loc[4,"value"]+=changeB
    for table,role,name in [(m,'observations','b-actual-fit-sites'),(y,RESOURCE,'c-actual-independent-correction')]:
        if role==RESOURCE:
            if fault=='missing': continue
            if fault=='reuse':
                table.attrs["source_id"]=m.attrs["source_id"]
            if fault=='held':
                table['partition']=['holdout']+['train']*(len(table)-1)
            if fault=='clock':
                import pandas as pd
                table['time']+=pd.Timedelta(minutes=11)
        ds=table_dataset(table,crs='EPSG:4326').assign_attrs(table.attrs,ecodata_resource_role=role,
              ecodata_resource_for=d.attrs['source_id'],ecodata_resource_variable=V)
        ds.to_netcdf(folder/(name+'.nc'))
        if role==RESOURCE and fault in {'ambiguity','explicit_ambiguity'}:
            ds.assign_attrs(source_id='extra-explicitly-linked-uncertain-second-source').to_netcdf(folder/'z-ambiguous.nc')
    if c.auxiliaries and fault!='missing_elevation':
        aux=c.auxiliaries[0].assign_attrs(ecodata_resource_role='auxiliary',ecodata_resource_for=d.attrs['source_id'],
            ecodata_resource_variable=V)
        aux.to_netcdf(folder/'d-static-independent-elevation.nc')
        if fault=='ambiguous_elevation':
            aux.assign_attrs(source_id='second-distinct-elevation-selection').to_netcdf(folder/'e-duplicate-elevation.nc')
    scan,_=Scanner().scan(folder)
    ids={}
    for k,row in enumerate(scan['rows'],1):
        var=V if row['name']=='a-primary.nc' else ('surveyed_elevation' if 'elevation' in row['name'] else 'value')
        x=next(j for j,field in enumerate(row['fields'],1) if field['name']==var)
        ids[row['name']]=f'D{k}.F{x}'
    protocol=make_field_workflow_protocol(scan,{'fields':list(ids.values())},{},{})
    graph=dict(nodes=[dict(id='A',algorithm=a,parents=[ids['a-primary.nc']],parameters={}),
                      dict(id='B',algorithm=b,parents=['A'],parameters={k:v for k,v in c.parameters.items() if k.startswith('gp_') and isinstance(v,(int,float))})],output='B')
    choice={}
    if fault=="explicit_ambiguity":
        choice={"resource_bindings":{RESOURCE:ids["c-actual-independent-correction.nc"]}}
    found=field_workflow_option(dict(graph=graph,variable=V,**choice),dict(id='independent-two-cohort-desktop-B46',field_workflow_protocol=protocol))
    assert set(found['resource_bindings'])==({'observations',RESOURCE,'auxiliary'} if c.auxiliaries else {'observations',RESOURCE})
    return scan,found


def selected(scan,row):
    verify(scan,[row])
    assert row.get("field_trial_passed"),row["field_trials"]
    r=selected_result(scan,row)
    report,=r["original_report"]
    assert report["output_read_back"] and report["quality"]=="QUALITY_ACCEPTED"
    assert "formal_acceptance" not in report
    (_,data),=r["files"]
    with xr.open_dataset(BytesIO(data)) as reopened:
        assert reopened.time.values==T
        return reopened[V].values.copy()


@pytest.mark.parametrize("method",METHODS)
def test_ordinary_chooses_linked_roles_then_verifies_real_independent_effects(tmp_path,method):
    q,p=proposal(tmp_path/"original",method)
    a,= [x for x in p["automatic_connections"] if x["node"]=="A" and x["role"]=="observations"]
    b,= [x for x in p["automatic_connections"] if x["node"]=="B" and x["role"]==RESOURCE]
    assert a["field"]!=b["field"]
    z=selected(q,p)
    left=selected(*proposal(tmp_path/"shift-a",method,changeA=.72))
    right=selected(*proposal(tmp_path/"shift-b",method,changeB=.67))
    assert np.max(abs(left-z))>.049 and np.max(abs(right-z))>.1


@pytest.mark.parametrize("fault",["missing","ambiguity","explicit_ambiguity","reuse","held","clock"])
def test_ordinary_refuses_missing_ambiguity_or_nonindependent_train(tmp_path,fault):
    if fault in {"missing","ambiguity","explicit_ambiguity"}:
        with pytest.raises(ValueError,match="未找到唯一"):
            proposal(tmp_path/"fault","fusion.idw",fault=fault)
        return
    scan,option=proposal(tmp_path/"fault","fusion.idw",fault=fault)
    verify(scan,[option])
    assert not option["field_trial_passed"]
    reason=option["field_trials"][-1]["failure"]["reason"]
    assert {"held":"保护行","clock":"exact independent measured epoch","reuse":"must be disjoint"}[fault] in reason

@pytest.mark.parametrize("fault",["missing_elevation","ambiguous_elevation"])
def test_regression_requires_unique_checked_a_only_elevation(tmp_path,fault):
    with pytest.raises(ValueError,match="明确关联当前数据的 auxiliary"):
        proposal(tmp_path/"fault","station.pykrige_regression",fault=fault)


def test_ordinary_gp_never_uses_acceptance_measurements_for_either_fit(tmp_path):
    from contextlib import ExitStack
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs

    scan,row=proposal(tmp_path/"scoped","fusion.idw")
    with ExitStack() as stack, pytest.raises(ValueError,match="冻结验收分区"):
        bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,
            resources=row["resource_bindings"],variable=V,registry=platform_registry(),sample_phase="acceptance")
