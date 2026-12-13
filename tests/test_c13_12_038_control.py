from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_c12_recovered_area_fusion import assets,V,MASK,MODEL,SCALE
from test_fix50_cycle010_fusion_pairs import saved
from test_remediation50_cycle010_exact_historical_boundaries import typed_a

@pytest.mark.parametrize("variant",[0,1])
def test_c13_12_038_actual_source_scaling_is_absorbed_in_same_site_affine(tmp_path,variant):
    data=assets(tmp_path/"plain-physical",variant,SCALE)
    app,old,point,early,m,ref=[data[k] for k in ("A.nc","H.nc","P.nc","HP.nc","M.nc","O.nc")]
    cfg=AlgorithmContext((EcoDataBundle(app),),V,"continuous",model_constraints=dict(unit="mm/day",nonnegative=True),
        parameters=dict(calibration_source_id=MODEL,adjustment_kind="+",historical_simulation=m[V].assign_attrs(split="train"),
                        training_reference=ref[V].assign_attrs(split="train")))
    adjusted_app,adjusted_old=(typed_a(cfg,d,SCALE) for d in (app,old))
    assert float(abs(adjusted_app[V]-app[V]).max())>.1
    a_disk=saved(adjusted_app,V);np.testing.assert_array_equal(a_disk[V],adjusted_app[V])
    loc={k:float(point[k].item()) for k in ("lat","lon")}
    nearest=lambda d: d[V].sel(**loc,method="nearest").values
    x,x0,p,p0=map(nearest,(app,old,adjusted_app,adjusted_old))
    delta=p-x
    np.testing.assert_allclose(delta,delta[0],atol=1e-10,rtol=0)
    np.testing.assert_allclose(p0-x0,delta[0],atol=1e-10,rtol=0)
    gauge=early[V].values[:,0,0]
    raw=np.polyval(np.polyfit(x0,gauge,1),x)
    with_a=np.polyval(np.polyfit(p0,gauge,1),p)
    np.testing.assert_allclose(with_a,raw,atol=1e-10,rtol=0)
    c=replace(cfg,sources=(EcoDataBundle(app),EcoDataBundle(point)),
             target_lat=(loc["lat"],),target_lon=(loc["lon"],),
             parameters={**cfg.parameters,"allow_training":True,"sampling":"nearest",
                "prior_resources":{"historical_simulation":old,"training_reference":early}})
    b=("B","fusion.station_grid_affine",["source:0","source:1"],{})
    independent=run(c,graph(b)).data.dataset;disk=saved(independent,V)
    values=disk[V].values[:,0,0]
    np.testing.assert_allclose(values[MASK],raw[MASK],atol=1e-9,rtol=0)
    seen=point[V].values[:,0,0];known=np.isfinite(seen)
    np.testing.assert_array_equal(values[known],seen[known])
    other=early.copy(deep=True);other[V].values+=.63
    c_changed=replace(c,parameters={**c.parameters,"prior_resources":{"historical_simulation":old,"training_reference":other}})
    out=run(c_changed,graph(b)).data.dataset[V].values[:,0,0]
    np.testing.assert_allclose(out[MASK]-values[MASK],.63,atol=1e-9,rtol=0)
    with pytest.raises((ValueError,DAGError)) as rejected:
        run(c,graph(("A",SCALE,["source:0"],{}),("B",b[1],["A","source:1"],{})))
    print(json.dumps(dict(original_id="12-038",variant=variant,actual_A_additive_delta=float(delta[0]),
        actual_independent_B_only=float(abs(out[MASK]-values[MASK]).max()),
        A_changes_own_area_but_same_affine_signal=float(abs(with_a-raw).max()),
        combined_refusal=str(rejected.value),netcdf=True)))
