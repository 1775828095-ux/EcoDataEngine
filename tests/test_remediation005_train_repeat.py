"""Every necessary fit works independently, not as repeated serial corrections."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.pair_processing import artifact
from test_remediation003_train_repeat import possibilities, test_alternative_actual_methods_work_separately_but_reject_repeat_serial as reject
from test_batch021_history_output_directions import netcdf,graph,run
from test_remediation001_spatial_quantile_prior import VAR,datasets,MEDIAN
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle

QDM="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
EXT="bias.xsdba_extreme"
DYN="bias.dynamic_regime"


@pytest.mark.parametrize("case,a,b",[("05-039",QDM,EXT),("05-059",QDM,EQM),("05-094",EQM,DQM)])
def test_exact_serial_block_with_both_working_independently(possibilities,case,a,b):
    reject(possibilities,case,a,b)


def observed_history(early):
    """Measured earlier daily sensor means at 36 surveyed model centers."""
    lon,lat=np.meshgrid(early.lon.values,early.lat.values)
    temp=early[VAR].mean("time").values
    return pd.DataFrame(dict(station_id=[f"survey-{i}" for i in range(lat.size)],
         latitude=lat.ravel(),longitude=lon.ravel(),value=temp.ravel(),unit="K",split="train",qc_flag="VALID"),
         ).rename_axis("row")


@pytest.mark.parametrize("variant",[0,1])
def test_actual_dynamic_and_qdm_compete_instead_of_stacking(variant):
    app,old,obs,held=datasets(MEDIAN,variant)
    prior_obs=observed_history(obs)
    obs.attrs.update(source_role="measured")
    for ds in (app,old,obs):
        ds[VAR].attrs["spatial_semantics"]="point"  # Exact surveyed center support, never cell area.
    param=dict(historical_simulation=old[VAR].assign_attrs(split="train"),
               training_reference=obs[VAR].assign_attrs(split="train"),
               calibration_source_id=app.attrs["source_id"],nquantiles=10)
    # Fit an independent Dynamic control on original earlier point surveys and
    # original matched earlier model. Its single valid output is not a QDM source.
    proof=AlgorithmContext((EcoDataBundle(old),),VAR,"continuous",observations=prior_obs)
    a=run(proof,graph(("A",DYN,["source:0"],{}))).data.dataset
    a_fx=float(abs(a[VAR]-old[VAR]).max());assert a_fx>.2
    netcdf(a,VAR)
    ctx=AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",parameters=param,observations=prior_obs)
    b=run(ctx,graph(("B",QDM,["source:0"],{}))).data.dataset
    b_fx=float(abs(b[VAR]-app[VAR]).max());assert b_fx>.2
    netcdf(b,VAR)
    # Actual A output in a fresh process/file is also rejected; its support is
    # not the original model's distribution even with dated prior measurements.
    f,_=artifact(a,"earlier-dynamic-not-raw.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        from_disk=nc.load()
        np.testing.assert_array_equal(from_disk[VAR],a[VAR])
        assert from_disk.attrs["bias_adjustment_applied"]==DYN
    b_after=[("A",DYN,["source:0"],{}),("B",QDM,["A"],{})]
    with pytest.raises(ValueError,match="second bias correction"):
        run(ctx,graph(*b_after))
    with pytest.raises(ValueError,match="second bias correction"):
        run(ctx,graph(b_after[0],("U","units.harmonize",["A"],{"target_unit":"degC"}),("B",QDM,["U"],{})))
    with pytest.raises(ValueError,match="second bias correction"):
        run(replace(ctx,sources=(EcoDataBundle(from_disk),)),graph(("B",QDM,["source:0"],{})))
    print(json.dumps(dict(case="05-099",variant=variant,each_actual_A_change=a_fx,each_actual_B_change=b_fx,
                          prior_pairs=len(old.time),actual_days=len(app.time),independent_measured_centres=len(prior_obs),
                          serial_blocked=True,legal_physical_units_bridge_blocked=True,detached_blocked=True,readback=True)))
