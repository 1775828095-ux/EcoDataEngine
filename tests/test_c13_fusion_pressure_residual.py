from dataclasses import replace
import os,json
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset
from test_areal_support_boundaries import operation,run
from test_pressure_level_consumers import raw_profile,pnode
from test_workflow_spatial_gap49 import stations,CAL_POINTS,FINE
from test_fix50_cycle010_fusion_pairs import saved

@pytest.mark.parametrize("variant,p",[(0,875.),(1,855.)])
def test_c13_actual_pressure_and_same_true_utc_independent_residual(variant,p):
    raw=raw_profile(); raw.attrs.update(source_role="simulation")
    raw.x.attrs.setdefault("physical_definition","instantaneous true pressure-level thermal model")
    rows=stations(CAL_POINTS,prefix=f"distinct measured pressure cohort {variant}").drop(columns="z").assign(pressure=p,pressure_unit="hPa")
    rows.attrs.update(source_id=f"actual independent aerial in-situ observations {variant}",source_role="measured",
                      crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous",physical_definition=raw.x.attrs["physical_definition"])
    c=__import__("test_workflow_spatial_gap49",fromlist=["ctx"]).ctx(raw,target=FINE)
    def local(d,o):
        point=table_dataset(o,crs="EPSG:4326").assign_attrs(o.attrs)
        return replace(c,sources=(EcoDataBundle(d),EcoDataBundle(point)))
    a=pnode(levels=(900.,p)); b=operation("B","fusion.residual",["A","source:1"])
    live=run(c,a); assert live.pressure.size==2 and np.isfinite(live.x).all()
    if os.getenv("C13_SEALED")=="1":
        with pytest.raises((ValueError,DAGError)) as exc:run(local(raw,rows),a,b)
        print(json.dumps(dict(original_id="12-078",variant=variant,baseline=str(exc.value)))); return
    out=run(local(raw,rows),a,b)
    assert out.pressure.ndim==0 and out.pressure.item()==p and out.pressure.attrs["units"]=="hPa"
    np.testing.assert_allclose(out.background_value,live.x.sel(pressure=p),atol=1e-10,rtol=0)
    np.testing.assert_allclose(out.x,out.background_value+out.residual_correction,atol=1e-10,rtol=0)
    delta=raw.copy(deep=True);delta.x.values[1,2,2]+=1.63
    moved=run(local(delta,rows),a,b); da=float(abs(moved.x-out.x).max());assert da>.05
    varied=run(local(raw,rows.assign(value=rows.value+.71)),a,b)
    db=float(abs(varied.x-out.x).max());assert db==pytest.approx(.71)
    good=rows.assign(pressure=p*100,pressure_unit="Pa")
    np.testing.assert_allclose(run(local(raw,good),a,b).x,out.x,atol=1e-10,rtol=0)
    for invalid in (rows.assign(pressure=p+13.),rows.assign(time=rows.time+pd.Timedelta(minutes=14)),
        rows.assign(unit="mm/day"),rows.assign(split="holdout"),
        rows.drop(columns=["pressure","pressure_unit"]).assign(z=p)):
        with pytest.raises((ValueError,DAGError)):run(local(raw,invalid),a,b)
    again=saved(out,"x");np.testing.assert_array_equal(again.x,out.x);assert again.pressure.item()==p
    print(json.dumps(dict(original_id="12-078",variant=variant,A_only=da,B_only=db,pressure=p,netcdf=True,entry="registered")))
