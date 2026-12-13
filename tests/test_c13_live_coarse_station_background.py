from dataclasses import replace
from io import BytesIO
import json,os
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_fix50_cycle008_fusion_pairs import setup_native
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation011_station_routes import instrument,interior

A="raster_task.coarse_consistency"
CASES={"12-075":"station.metpy_barnes","12-095":"station.pykrige_regression"}
SEALED=os.getenv("C13_COARSE_STATION_SEALED")=="1"
ERROR=(DAGError,SchemaError,ValueError)


def scene(i,b):
    c,raw,_,_,unused=setup_native("09-023",i);v=c.variable
    clock=raw.time
    axis=lambda s: grid_edges(raw,s)[::4]
    from test_fix50_cycle006_fusion_pairs import cells_with_edges
    coarse=cells_with_edges(axis("lat"),axis("lon"),v,
          np.array([[282.36,283.61],[284.98,286.35]])+i*.36,raw[v].attrs,
          identity=f"separate original coarse area spectrometer {i}",role="measured",clock=clock)
    raw=raw.assign_attrs(source_id=f"distinct original native model c13 {i}").copy(deep=True)
    raw[v].attrs.update(data_kind="continuous")
    c=replace(c,sources=(EcoDataBundle(raw),),target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values))
    geometry=raw.drop_vars(v).assign_attrs(source_id=f"actual original native geometry {i}",source_role="target_geometry")
    final=interior(raw,clock.values,i)
    m=instrument(raw,clock.values,i)
    c=replace(c,parameters=dict(target_grid=geometry,coarse_reference=coarse,observation_crs="EPSG:4326",
                                **{RESOURCE:m,RESULT_TARGET:final}))
    nodes=(("A",A,["source:0"],{}),("B",b,["A"],{"search_radius":170000,"minimum_neighbors":3} if b.endswith("barnes") else {}))
    return c,raw,coarse,m,geometry,final,nodes


def reopened(ds,v):
    (_name,raw),_=artifact(ds,"c13-actual-coarse-station.nc",v)
    with xr.open_dataset(BytesIO(raw)) as f:return f.load()


def area_out(c,coarse,raster):
    v=c.variable
    ay=overlap_weights(grid_edges(raster,"lat"),grid_edges(coarse,"lat"),True)
    ax=overlap_weights(grid_edges(raster,"lon"),grid_edges(coarse,"lon"))
    return float(abs(ay@raster[v].values@ax.toarray().T-coarse[v].values).max())


@pytest.mark.parametrize("rid",list(CASES))
@pytest.mark.parametrize("i",[0,1])
def test_coarse_and_separate_measured_station_both_change_real_B(rid,i):
    b=CASES[rid];c,raw,coarse,m,g,final,nodes=scene(i,b);v=c.variable
    qa=run(c,graph(nodes[0])).data.dataset
    assert area_out(c,coarse,qa)<1e-7 and not np.allclose(raw[v],qa[v])
    if SEALED:
        with pytest.raises(ERROR) as caught:run(c,graph(*nodes))
        print(json.dumps(dict(original_id=rid,variant=i,old_refuses=str(caught.value),standalone_QP=True)))
        return
    full=graph(*nodes)
    base=run(c,full);read=reopened(base.data.dataset,v)
    p=backend_report(base,b)
    assert p["parent_numeric_values_used"] and p["verified_independent_measured_residual_parent"]==A
    assert p["training_count"]==len(m) and not p["test_used_for_fitting"]
    assert read.attrs["raw_station_values_kept_distinct"] if "raw_station_values_kept_distinct" in read.attrs else not read.attrs["point_measurements_created"]
    assert read[v].attrs["source_role"]=="model_estimate" and read[v].attrs.get("areal_support_status")
    for k in ("lat","lon","time"):np.testing.assert_array_equal(read[k],final[k])
    changed=raw.copy(deep=True);changed[v].values[2:6,2:6]+=2.2
    changed_a=replace(c,sources=(EcoDataBundle(changed),))
    via_a=run(changed_a,full).data.dataset
    assert area_out(c,coarse,run(changed_a,graph(nodes[0])).data.dataset)<1e-7
    other=m.copy(deep=True);other.loc[4:11,"value"]+=.93
    via_b=run(replace(c,parameters={**c.parameters,RESOURCE:other}),full).data.dataset
    coarse2=coarse.copy(deep=True);coarse2[v].values[1,0]+=.60
    via_coarse=run(replace(c,parameters={**c.parameters,"coarse_reference":coarse2}),full).data.dataset
    da,db,dc=(float(abs(read[v]-d[v]).max()) for d in (via_a,via_b,via_coarse))
    assert min(da,db,dc)>1e-3,(rid,da,db,dc)
    diag={"12-075":"metpy_live_background","12-095":"live_native_modeled_covariate"}[rid]
    assert diag in read
    np.testing.assert_array_equal(read[diag],via_b[diag])
    assert not np.allclose(read[diag],via_a[diag])
    for bad in (coarse.assign_attrs(source_role="simulation"),coarse.assign_attrs(source_id=m.attrs["source_id"]),
                coarse.assign_attrs(dataset_split="locked"),coarse.assign_coords(time=coarse.time+np.timedelta64(11,"m")),
                coarse.drop_vars(coarse.lat.attrs["bounds"])):
        with pytest.raises(ERROR):
            run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),full)
    for bad in (m.assign(time=m.time+pd.Timedelta(hours=2)),m.assign(unit="degC"),
                m.assign(split=["holdout"]+["train"]*(len(m)-1))):
        bad.attrs.update(m.attrs)
        with pytest.raises(ERROR):run(replace(c,parameters={**c.parameters,RESOURCE:bad}),full)
    wrong_operator=np.zeros((coarse[v].size,raw[v].size),dtype=float)
    with pytest.raises(ERROR,match="verified native CF footprint"):
        run(replace(c,parameters={**c.parameters,"degradation_operator":wrong_operator}),full)
    detached=replace(c,sources=(EcoDataBundle(qa),))
    with pytest.raises(ERROR):run(detached,graph(("B",b,["source:0"],nodes[1][3])))
    print(json.dumps(dict(original_id=rid,variant=i,A_only=da,B_only=db,independent_coarse=dc,
                    netcdf=True,A_coarse_error=area_out(c,coarse,qa),mode="registered",with_detached_negative=True)))
