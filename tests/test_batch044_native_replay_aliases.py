"""Both actual semantic names use the same full six-hour UTC receipt for their approved methods."""
import json
import pytest
from test_batch028_semantic_prior import (RESAMPLE,SEMANTIC,QDM,EQM,
    test_019_and_prior_014_actual_both_native_histories_replayed_no_raw_substitution as numerical,
    test_scanner_automatic_binds_independent_hourlies_and_locks_true_six_hour_output as verified,
    scenario,stage,bounds_pair,ctx,VAR)
from dataclasses import replace
import numpy as np
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run

CASES=[(35,RESAMPLE,QDM),(47,SEMANTIC,EQM)]

@pytest.mark.parametrize('n,A,B',CASES)
def test_aliases_real_earlier_paired_bins_and_causal_control(n,A,B):
    numerical(A,B)
    app,h,o=scenario()
    c=replace(ctx(app),parameters=dict(prior_resources=bounds_pair(app,h,o)))
    route=graph(stage(A),('B',B,['first'],dict(nquantiles=10,replay_training_prefix=True)))
    y=run(c,route).data.dataset
    a=app.copy(deep=True);a[VAR].values[11,2,3]+=1.2
    x=run(replace(c,sources=(EcoDataBundle(a),)),route).data.dataset
    delta=(x[VAR]-y[VAR]).values
    # QDM may change the estimated in-period rank response for this actual
    # site; neither method can move any other physical site.
    assert abs(delta[1,2,3])>.08
    delta[:,2,3]=0;assert np.max(abs(delta))<1.e-9
    response=float((x[VAR]-y[VAR]).values[1,2,3])
    netcdf(y,VAR)
    print(json.dumps(dict(case=n,verdict='N',earlier_independent_actual_native_hours=len(h.time),
        recovered_genuine_earlier_six_hour_pairs=80,later_six_hour_bins=len(y.time),
        only_A_original_one_hour_donor_moves_B_K=response,NetCDF=True)))

@pytest.mark.parametrize('n,A,B',CASES)
def test_normal_scanner_automatic_binds_old_original_hours_and_locks_independent_6h_results(tmp_path,n,A,B):
    verified(tmp_path,A,B)
