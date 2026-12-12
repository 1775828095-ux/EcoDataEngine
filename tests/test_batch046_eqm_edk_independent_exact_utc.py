"""EQM's actual native case contributes drift, with independent later instruments."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid, pair, VAR
from test_batch038_dqm_edk_live_utc import setup

A="bias.xsdba_eqm"
B="fusion.kriging_edk"


def case():
    c,raw,obs,_=setup()
    h=physical_grid("2022-06-14T08",96,instantaneous=True)
    ref=physical_grid("2022-06-14T08",96,reference=True,instantaneous=True)
    fit=pair(raw,h,ref)
    for k,ds in (("historical_simulation",h),("training_reference",ref)):
        fit[k].attrs.update(source_role=ds.attrs["source_role"],source_id=ds.attrs["source_id"])
    c=replace(c,parameters={**c.parameters,**fit})
    a=("actual_EQM",A,["source:0"],dict(adjustment_kind="+",nquantiles=10))
    b=("actual_EDK",B,["actual_EQM"],{})
    return c,raw,obs,a,b


def test_real_eqm_drift_independent_current_measurements_and_roundtrip():
    c,raw,obs,a,b=case()
    result=run(c,graph(a,b))
    out=result.data.dataset
    r=backend_report(result,B)
    assert r["actual_verified_eqm_drift"] and r["parent_numeric_values_used"]
    assert "uncertainty" not in out and r["conditional_kriging_uncertainty_not_published"]
    assert out.time.dims==() and out.time.values==raw.time.values[0]
    p=raw.copy(deep=True);p[VAR].values[0,-2:,-2:]+=1.41
    up=run(replace(c,sources=(EcoDataBundle(p),)),graph(a,b)).data.dataset
    q=obs.copy(deep=True);q.loc[0,"value"]+=.62
    bn=run(replace(c,observations=q),graph(a,b)).data.dataset
    assert float(abs(up[VAR]-out[VAR]).max())>.2
    assert float(abs(bn[VAR]-out[VAR]).max())>.2
    with xr.open_dataset(BytesIO(artifact(out,"actual-eqm-and-independent-edk.nc",VAR)[0][1])) as disk:
        np.testing.assert_array_equal(disk[VAR],out[VAR])
        np.testing.assert_array_equal(disk.time,out.time)


def test_actual_eqm_handoff_does_not_reuse_earlier_instrument_or_forgotten_clock():
    c,raw,obs,a,b=case()
    reg=platform_registry()
    live=reg.get(A).run(replace(c,parameters={**c.parameters,**a[3]})).data
    plugin=reg.get(B)
    child=replace(c,sources=(live,))
    expect=(("times differ",obs.assign(time=obs.time+pd.Timedelta(minutes=7))),
            ("quantity and unit",obs.assign(unit="mm")),("split=train",obs.assign(split="holdout")))
    for needle,tab in expect:
        r=plugin.compatibility(replace(child,observations=tab))
        assert not r.eligible and needle in r.reasons[0],r
    reused=obs.copy(deep=True)
    reused.attrs["source_id"]="  "+str(c.parameters["training_reference"].attrs["source_id"]).upper()+" "
    r=plugin.compatibility(replace(child,observations=reused))
    assert not r.eligible and "differ from both earlier" in r.reasons[0],r
    loose=replace(c,parameters={**c.parameters,
                    "training_reference":c.parameters["training_reference"].assign_attrs(source_id=raw.attrs["source_id"])})
    with pytest.raises(ValueError,match="independently measured sources"):
        run(loose,graph(a,b))
    assert not plugin.compatibility(replace(child,sources=(EcoDataBundle(live.dataset),))).eligible
