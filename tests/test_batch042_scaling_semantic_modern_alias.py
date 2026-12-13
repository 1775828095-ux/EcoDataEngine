"""Modern semantic alias may only use the actual bounded earlier six-hour Scaling contract."""
import json
from dataclasses import replace
import numpy as np
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch028_semantic_prior import (scenario,stage,bounds_pair,ctx,VAR,RESAMPLE,SCALING,
    test_019_and_prior_014_actual_both_native_histories_replayed_no_raw_substitution as existing_numeric,
    test_scanner_automatic_binds_independent_hourlies_and_locks_true_six_hour_output as existing_scanner)

def test_038_modern_alias_controls_actual_numerical_same_earlier_prefix():
    existing_numeric(RESAMPLE,SCALING)
    raw,past,obs=scenario()
    c=replace(ctx(raw),parameters=dict(prior_resources=bounds_pair(raw,past,obs)))
    g=graph(stage(RESAMPLE),('bias',SCALING,['first'],dict(replay_training_prefix=True)))
    reference=run(c,g).data.dataset
    donor=raw.copy(deep=True);donor[VAR].values[17,2,3]+=1.14
    altered=run(replace(c,sources=(EcoDataBundle(donor),)),g).data.dataset
    delta=(altered[VAR]-reference[VAR]).values
    assert np.argwhere(abs(delta)>1.e-9).tolist()==[[2,2,3]]
    assert np.isclose(delta[2,2,3],.19)
    netcdf(reference,VAR)
    print(json.dumps(dict(case=38,verdict='N',genuine_independent_native_earlier_hours=len(past.time),
        genuine_earlier_fit_windows=80,later_true_6h_windows=24,A_only_B_delta_K=delta[2,2,3],NetCDF=True)))

def test_038_ordinary_scanner_matches_both_early_independent_inputs_and_keeps_lock(tmp_path):
    existing_scanner(tmp_path,RESAMPLE,SCALING)
