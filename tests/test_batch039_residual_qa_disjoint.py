"""The typed A gauge product remains separate from QA fit/weight gauges."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch033_two_independent_residual_cohorts import A, T, V, arrange, make_parent, run

B=dict(id="b",algorithm="fusion.quality_aware",parents=["a","source:2"],parameters={})


def fixture():
    c,first,q=arrange()
    field=c.sources[0].dataset.copy(deep=True).assign_attrs(source_id="separate-third-QA-model")
    yy,xx=np.indices(field[V].shape)
    field[V].values[:]+=.41-.011*yy+.034*np.cos(.63*xx+.41*yy)
    q.loc[q.index[-2:],"split"]="validation"
    q.attrs.update(quality_validation_scope="development_only")
    c=replace(c,sources=(*c.sources,EcoDataBundle(field)),observations=q,
              parameters={**c.parameters,"require_verified_quality_observations":True})
    return c,first


def test_actual_two_independent_fits_use_recomputed_background_and_save_native_time():
    c,first=fixture()
    original=run(c,A)
    end=run(c,A,B)
    changed=first.copy(deep=True);changed.loc[4,"value"]+=.60
    aa=run(replace(c,sources=(c.sources[0],make_parent(changed),c.sources[2])),A,B)
    obs=c.observations.copy(deep=True);obs.loc[0,"value"]+=.47
    np.testing.assert_array_equal(run(replace(c,observations=obs),A)[V],original[V])
    bb=run(replace(c,observations=obs),A,B)
    assert float(abs(aa[V]-end[V]).max())>.025
    assert float(abs(bb[V]-end[V]).max())>.015
    f,_=artifact(end,"native-residual-distinct-qa",V)
    with xr.open_dataset(BytesIO(f[1])) as reopened:
        np.testing.assert_array_equal(reopened[V],end[V])
        assert reopened.time.values==T


@pytest.mark.parametrize("problem",["source","station_id","location","model_peer","loose_file"])
def test_same_source_site_or_unverified_file_cannot_supply_independent_quality_fit(problem):
    c,first=fixture()
    q=c.observations
    if problem=="source":q.attrs["source_id"]=first.attrs["source_id"]
    if problem=="station_id":q.loc[0,"station_id"]=first.loc[4,"station_id"]
    if problem=="location":q.loc[0,["latitude","longitude"]]=first.loc[4,["latitude","longitude"]]
    if problem=="model_peer":
        peer=c.sources[2].dataset.assign_attrs(source_id=first.attrs["source_id"])
        c=replace(c,sources=(*c.sources[:2],EcoDataBundle(peer)))
    if problem=="loose_file":
        exported=run(c,A)
        c=replace(c,sources=(EcoDataBundle(exported),c.sources[2]))
        with pytest.raises(ValueError,match="actual scoped residual fitting provenance"):
            run(c,dict(B,parents=["source:0","source:1"]))
    else:
        with pytest.raises(ValueError,match="must be disjoint from actual residual fitting stations"):
            run(c,A,B)
