"""Optional cross-round regression for genuine EDK→independent GP at exact pressure."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch019_edk_already_selected_time import freeze, EDK, TIME, P, n, run, pnode

def setup():
    acontext,raw=freeze()
    acontext=replace(acontext,parameters={**acontext.parameters,
      "gp_length_scale_m":33000.,"gp_signal_std":.4,"gp_noise_std":.16,"observation_crs":"EPSG:4326"})
    bp=acontext.observations.iloc[:7].copy(deep=True)
    bp.loc[:,"latitude"]=np.array([.48,.55,.59,.73,.88,1.04,1.25])
    bp.loc[:,"longitude"]=np.array([.55,.69,.74,.94,.57,1.14,1.33])
    bp.loc[:,"value"]=np.array([6.8,7.1,6.71,8.38,7.59,9.41,8.72])
    bp.loc[:,"station_id"]=[f"independent-phase-B-pressure-observation-{i}" for i in range(len(bp))]
    bp.attrs.update(source_id="independent-later-B-recipient-pressure-cohort")
    return acontext,bp,raw,pnode(id="level"),n("edk",EDK,"level"),n("gp","fusion.gp_residual","edk")

def use(c,bp):
    return replace(c,parameters={**c.parameters,"gp_pressure_observations":bp})

def positive():
    c,bp,raw,pre,a,b=setup()
    base=run(use(c,bp),pre,a,b)
    out=base.data.dataset
    def gp_moved(dst):
        return float(abs(dst.data.dataset.x-out.x).max())
    bp_shift=bp.copy(deep=True);bp_shift.loc[0,"value"]+=.5
    c_shift=raw.copy(deep=True);c_shift.x.values[:,5,5]+=.41
    a_only=gp_moved(run(replace(use(c,bp),sources=(EcoDataBundle(c_shift),)),pre,a,b))
    b_only=gp_moved(run(use(c,bp_shift),pre,a,b))
    p_equiv=bp.assign(pressure=P*100.,pressure_unit="Pa")
    np.testing.assert_array_equal(run(use(c,p_equiv),pre,a,b).data.dataset.x,out.x)
    rec=base.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert rec["disjoint_measured_fit"] and rec["training_count"]==len(bp)
    assert a_only>.01 and b_only>.25
    file,_=artifact(out,"b027-verified-edk-pressure-gp.nc","x")
    with xr.open_dataset(BytesIO(file[1])) as read:
        np.testing.assert_array_equal(read.x,out.x)
        assert read.pressure.item()==P and read.pressure.attrs["units"]=="hPa" and read.time.values==TIME
        return dict(cross_batch=26,direction=89,registered_exact_size=read.x.size,A_only=a_only,B_only=b_only,
                  same_hPa_and_Pa=True,nc=sha256(read.x.values.tobytes()).hexdigest())

def negatives():
    c,bp,raw,pre,a,b=setup()
    wrong_id=bp.copy(deep=True);wrong_id.loc[0,"station_id"]=c.observations.iloc[0].station_id
    wrong_loc=bp.copy(deep=True);wrong_loc.loc[0,["latitude","longitude"]]=c.observations.iloc[0][["latitude","longitude"]]
    wrong_source=bp.copy(deep=True);wrong_source.attrs["source_id"]=c.observations.attrs["source_id"]
    cases={
          "same table reused":(c,"separate measured cohort"),
          "bad pressure":(use(c,bp.assign(pressure=P-50)),"same explicitly measured pressure"),
          "union by station ID":(use(c,wrong_id),"IDs and locations must be disjoint"),
          "union by coordinates":(use(c,wrong_loc),"IDs and locations must be disjoint"),
          "same source ID":(use(c,wrong_source),"IDs and locations must be disjoint"),
          "nearby wrong instant":(use(c,bp.assign(time=bp.time+pd.Timedelta(minutes=2))),"exactly the actual grid epoch"),
          "model masquerades as observations":(use(c,bp.copy().rename_axis("record")),"measured provenance"),
          "held only":(use(c,bp.assign(split="holdout")),"retained split=train"),
    }
    cases["model masquerades as observations"][0].parameters["gp_pressure_observations"].attrs["source_role"]="model_estimate"
    for name,(test,reason) in cases.items():
        try:
            run(test,pre,a,b)
        except ValueError as exc:
            assert reason in str(exc),(name,str(exc))
        else:
            raise AssertionError("unsafe continuation admitted: "+name)
    frozen=run(c,pre,a).data.dataset
    injected=replace(use(c,bp),sources=(EcoDataBundle(frozen),))
    try:
        run(injected,dict(b,parents=["source:0"]))
    except ValueError as exc:
        assert "actual selected-pressure EDK execution receipt" in str(exc),str(exc)
    else:
        raise AssertionError("imported dataset attested its own EDK parent")
    return dict(negative_count=len(cases)+1)


def test_registered_exact_edk_pressure_gp_uses_both_separate_sources():
    result=positive()
    assert result["registered_exact_size"]==36 and result["same_hPa_and_Pa"]

def test_rejects_wrong_pressure_duplicate_fit_held_or_imported_receipts():
    assert negatives()["negative_count"]==9
