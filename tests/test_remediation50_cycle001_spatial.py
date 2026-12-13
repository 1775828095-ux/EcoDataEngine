"""First repair cycle: exact directed rows, actual registered numeric paths."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS, Transformer
from scipy.spatial.distance import cdist

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch021_history_output_directions import area_pair, graph, netcdf
from test_core_cubic_area_support import areal, COARSE, FINAL, SOURCE, STAMP, VAR, geom

REG=platform_registry()
IDW="raster_task.fusion.idw"
ROLE="raster_idw_target_grid"
MID=((31.31,31.60,31.95,32.30,32.62),(-105.66,-105.38,-105.03,-104.64,-104.33))
QUERY=((31.38,31.78,32.18,32.49),(-105.54,-105.14,-104.76,-104.42))


def op(name, key, parent="source:0", **options):
    return (name,key,[parent],options)


def actual(c, *nodes):
    r=UnifiedAlgorithmPipeline(REG).run_graph(c,graph(*nodes),auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return r


def field(c,*nodes):
    return actual(c,*nodes).data.dataset


def attrs(ds,var=VAR):
    return ds.assign_attrs(source_id="cycle001-independent-original-weather-model",source_role="forecast")


def target(axes, stamp=None):
    g=geom(axes).assign_attrs(source_id="cycle001-independently-declared-evaluation-grid")
    if stamp is not None:
        g=g.assign_coords(time=xr.DataArray(stamp,attrs={"timezone":"UTC"}))
    return g


def context(ds, axes, *, var=VAR, unit="K", parameters=None, more=None):
    return AlgorithmContext(
        (EcoDataBundle(ds),),var,"continuous",*axes,parameters=parameters or {},
        model_constraints={"unit":unit,"output_unit":unit,**(more or {})})


def put(c,ds):
    return replace(c,sources=(EcoDataBundle(ds), *c.sources[1:]))


def rewrite(ds,var=VAR, jump=4.1, block=(slice(2,5),slice(3,6))):
    d=ds.copy(deep=True);d[var].values[block]+=jump
    return d


def witness(i,**kw):
    print(json.dumps(dict(original_id=i,**kw),ensure_ascii=False))


def independent_idw(source, axes, *, var=VAR, power=2.):
    # Reproduce the published inverse-distance rule with independent NumPy
    # normalized weights on a local azimuthal equidistant projection.
    tx,ty=np.meshgrid(axes[1],axes[0])
    ox,oy=np.meshgrid(source.lon.values,source.lat.values)
    metric=CRS.from_proj4(f"+proj=aeqd +lat_0={np.mean(ty)} +lon_0={np.mean(tx)} +datum=WGS84 +units=m")
    xy=Transformer.from_crs("EPSG:4326",metric,always_xy=True)
    distance=cdist(np.transpose(xy.transform(tx.ravel(),ty.ravel())),
                   np.transpose(xy.transform(ox.ravel(),oy.ravel())))
    z=source[var].values.ravel()
    result=[]
    for d in distance:
        near=d==0
        if near.any():
            result.append(z[near].mean())
        else:
            w=(d.min()/d)**power
            result.append(np.dot(w,z)/w.sum())
    return np.asarray(result).reshape(tx.shape)


@pytest.mark.parametrize("original_id,upstream",[
    ("02-015","raster_task.station.metpy_linear"),
    ("02-055","raster_task.spatial.bilinear"),
])
def test_separate_idw_target_runs_against_actual_model_centres(original_id,upstream):
    d=attrs(areal("point_estimate"))
    c=context(d,MID,parameters={ROLE:target(QUERY,STAMP)})
    a,b=op("A",upstream),op("B",IDW,"A")
    source=field(c,a)
    actual_result=actual(c,a,b)
    ds=actual_result.data.dataset
    report=actual_result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert report["used_modeled_centres_not_observations"] and report["boundary_extended_pixels"]==0
    assert report["target_geometry_source"]=="explicit_scoped_raster_idw_target_grid"
    np.testing.assert_array_equal(source.lat, MID[0])
    np.testing.assert_array_equal(source.lon, MID[1])
    np.testing.assert_array_equal(ds.lat, QUERY[0])
    np.testing.assert_array_equal(ds.lon, QUERY[1])
    np.testing.assert_allclose(ds[VAR],independent_idw(source, QUERY),atol=1e-10,rtol=0)
    np.testing.assert_array_equal(ds.time_bounds,d.time_bounds)
    assert ds[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert ds[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    assert ds[VAR].attrs["source_role"]=="model_estimate"
    shifted=field(put(c,rewrite(d)),a,b)
    delta=float(abs(shifted[VAR]-ds[VAR]).max())
    assert delta>.2
    without=replace(c,parameters={})
    with pytest.raises(ValueError,match="no new information|already on target"):
        actual(without,a,b)
    bad={
        "outside":target(((MID[0][0]-.01,*QUERY[0][1:]),QUERY[1]),STAMP),
        "clock":target(QUERY,STAMP+np.timedelta64(17,"m")),
        "held":target(QUERY,STAMP).assign_attrs(split="holdout"),
        "data":target(QUERY,STAMP).assign(observed=(("lat","lon"),np.ones((4,4)))),
        "wrong_crs":target(QUERY,STAMP).assign_attrs(crs="EPSG:3857"),
        "duplicate":target(QUERY,STAMP).assign_coords(lat=(list(QUERY[0][:-1])+[QUERY[0][-2]])),
    }
    for t in bad.values():
        with pytest.raises(ValueError):
            actual(replace(c,parameters={ROLE:t}),a,b)
    netcdf(source,VAR);netcdf(ds,VAR)
    witness(original_id,A_only=delta,NETCDF=True,negative_controls=list(bad),distinct_native_and_output=True)


def test_genuine_conservative_four_centres_feed_core_cubic_on_another_grid():
    d=attrs(areal())
    c=context(d,COARSE,parameters={"cubic_target_grid":target(FINAL)})
    a,b=op("A","spatial.conservative"),op("B","spatial.xarray_cubic","A")
    coarse=field(c,a)
    assert coarse[VAR].shape==(4,4) and coarse[VAR].attrs["spatial_semantics"]=="cell_mean"
    outcome=field(c,a,b)
    expected=field(context(coarse,FINAL,parameters={"cubic_target_grid":target(FINAL)}),op("B",b[1]))
    np.testing.assert_allclose(outcome[VAR],expected[VAR],rtol=0,atol=1e-10)
    assert outcome[VAR].shape==(5,5)
    assert outcome[VAR].attrs["spatial_semantics"]=="grid_estimate"
    shifted=field(put(c,rewrite(d)),a,b)
    amount=float(abs(shifted[VAR]-outcome[VAR]).max())
    assert amount>.2
    with pytest.raises(ValueError,match="four source samples"):
        actual(replace(c,target_lat=COARSE[0][:3],target_lon=COARSE[1][:3]),a,b)
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(context(outcome,COARSE),op("C","spatial.regrid.conservative"))
    netcdf(outcome,VAR)
    witness("02-007",A_only=amount,NETCDF=True,source_counts=[4,4],distinct_target=True)


def test_model_pm_aggregated_on_its_actual_grid_can_be_clipped():
    raw=attrs(areal("grid_estimate")).rename({VAR:"pm25"})
    raw.pm25.attrs.update(units="ug/m3", physical_variable="particulate_matter_2p5")
    raw.time.attrs.update(timezone="UTC")
    y,x=np.indices(raw.pm25.shape)
    raw.pm25.data=-2.5+.46*y+.64*x+.06*y*x
    c=context(raw,COARSE,var="pm25",unit="ug/m3",more={"nonnegative":True},
              parameters={"target_grid":target(COARSE)})
    a,b=op("A","spatial.xarray_mean"),op("B","raster_task.nonnegative","A")
    mean=REG.get(a[1]).run(c).data.dataset
    assert bool((mean.pm25<0).any())
    outcome=field(c,a,b)
    np.testing.assert_allclose(outcome.pm25,np.maximum(mean.pm25.values,0.),rtol=0,atol=1e-10)
    shifted=field(put(c,rewrite(raw,var="pm25",block=(slice(2,4),slice(2,4)))),a,b)
    delta=float(abs(shifted.pm25-outcome.pm25).max())
    assert delta>.5
    with pytest.raises(ValueError,match="explicitly nonnegative"):
        actual(replace(c,model_constraints={"unit":"ug/m3"}),a,b)
    d=context(mean,FINAL,var="pm25",unit="ug/m3",more={"nonnegative":True})
    with pytest.raises(ValueError,match="coordinate labels"):
        actual(d,op("B",b[1]))
    netcdf(outcome,"pm25")
    witness("02-046",A_only=delta,NETCDF=True,clipped=int((mean.pm25<0).sum()),same_product_grid=True)


def test_explicit_physical_conversion_then_live_idw_keeps_new_units():
    d=attrs(areal("point_estimate"))
    c=context(d,FINAL,unit="degC")
    a,b=op("A","units.harmonize",target_unit="degC"),op("B",IDW,"A")
    point=field(c,a)
    out=field(c,a,b)
    np.testing.assert_allclose(point[VAR],d[VAR]-273.15,rtol=0,atol=1e-10)
    np.testing.assert_allclose(out[VAR],independent_idw(point,FINAL),rtol=0,atol=1e-10)
    assert out[VAR].attrs["units"]=="degC"
    delta=float(abs(field(put(c,rewrite(d)),a,b)[VAR]-out[VAR]).max())
    assert delta>.2
    with pytest.raises(ValueError,match="WGS84"):
        actual(put(c,d.assign_attrs(crs="EPSG:3857")),a,b)
    with pytest.raises(ValueError,match="单位换算|dimension|unit"):
        actual(c,op("A","units.harmonize",target_unit="mm"),b)
    netcdf(out,VAR)
    witness("02-050",A_only=delta,NETCDF=True,output_unit="degC")


@pytest.mark.parametrize("original_id,name", [("02-032","min"),("02-037","median")])
def test_block_extrema_and_medians_are_not_area_averages(original_id,name):
    d=attrs(areal("cell_mean"))
    c=context(d,COARSE)
    a,b=op("A","spatial.xarray_"+name),op("B","spatial.regrid.conservative","A")
    qa=field(c,a)
    assert qa[VAR].attrs["spatial_semantics"]=="cell_"+name
    shifted=field(put(c,rewrite(d,block=(slice(2,4),slice(2,4)))),a)
    change=float(abs(qa[VAR]-shifted[VAR]).max());assert change>1
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(c,a,b)
    # Even fully matching UTC/CRS/unit and approved *different* geometry cannot
    # reinterpret a sample minimum or median as an original area average.
    c2=replace(c,target_lat=(31.5,32.5),target_lon=(-105.5,-104.5))
    with pytest.raises(ValueError,match="cell_mean or flux"):
        actual(put(c2,qa),op("B",b[1]))
    comparator=field(c2,op("B",b[1]))
    assert np.isfinite(comparator[VAR]).all() and comparator[VAR].shape==(2,2)
    netcdf(qa,VAR);netcdf(comparator,VAR)
    witness(original_id,A_changed=change,independent_true_area_B=True,NETCDF=True,hard_guard=True)


def test_prior_ratio_real_grid_can_do_regular_area_binned_minimum():
    app,old,obs,g=area_pair()
    v="precipitation"
    factor=float(obs[v].sum()/old[v].sum())
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(factor)),attrs=dict(calibration_source_id=app.attrs["source_id"],
          training_end=str(old.time.values[-1]),unit="mm/day"))
    p=dict(target_grid=g,fitted_state=state)
    c=context(app,(tuple(g.lat.values),tuple(g.lon.values)),var=v,unit="mm/day",parameters=p)
    a,b=op("A","bias.prior_series_ratio"),op("B","spatial.xarray_min","A")
    result=field(c,a,b)
    old_result=field(c,a)
    expected=np.min(old_result[v].values.reshape(len(app.time),2,2,2,2),axis=(2,4))
    np.testing.assert_allclose(result[v],expected,rtol=0,atol=1e-10)
    d=app.copy(deep=True);d[v].values[:,0:2,0:2]+=.46
    delta=float(abs(field(put(c,d),a,b)[v]-result[v]).max())
    assert delta>.3
    lone=app.isel(lat=[0],lon=[0])
    with pytest.raises(ValueError,match="two-dimensional rectilinear grid"):
        actual(put(c,lone),a,b)
    netcdf(result,v)
    witness("01-039",A_only=delta,NETCDF=True,physical_grid_not_single_station=True)


def test_single_station_affine_output_still_cannot_claim_area_maximum():
    from test_station_grid_fusion import fixture
    c,truth=fixture(rectilinear=True)
    v="precipitation"
    a=REG.get("fusion.station_grid_affine")
    x=a.run(c).data.dataset
    np.testing.assert_allclose(x[v],truth[v],atol=1e-10,rtol=0)
    d=c.sources[1].dataset.copy(deep=True);d[v].values[11, :, :]+=.6
    changed=a.run(replace(c,sources=(c.sources[0],EcoDataBundle(d)))).data.dataset
    diff=float(abs(changed[v]-x[v]).max());assert diff>.5
    coarse=((25.25,25.75),(-107.75,-107.25))
    trial=context(x,coarse,var=v,unit="mm/day")
    with pytest.raises(ValueError,match="two-dimensional rectilinear grid"):
        actual(trial,op("B","spatial.xarray_max"))
    # Verify B works on an independent complete spatial product, not a
    # mislabeled copy of the sole estimated time series.
    d=attrs(areal()).rename({VAR:v})
    d[v].values[:]=(d[v].values-280.)*.53
    d[v].attrs.update(units="mm/day", physical_variable="precipitation_amount",
                      physical_definition="native regional water-equivalent depth per day")
    raw=context(d,COARSE,var=v,unit="mm/day")
    y=field(raw,op("B","spatial.xarray_max"))
    assert y[v].shape==(4,4) and np.isfinite(y[v]).all()
    netcdf(x,v);netcdf(y,v)
    witness("01-040",A_changed=diff,NETCDF=True,independent_regional_B=True,hard_guard=True)


@pytest.mark.parametrize("original_id,upstream", [
    ("01-083","bias.xsdba_dqm"), ("01-084","spatial.nearest"), ("01-085","bias.xsdba_qdm"),
])
def test_idw_of_independent_stations_only_uses_parent_geometry(original_id,upstream):
    import pandas as pd
    from test_batch006_bilinear_quantile_replay import data, LAT, LON, SIM

    if upstream=="spatial.nearest":
        case = attrs(areal("point_estimate")).drop_vars("time_bounds")
        case.time.attrs.pop("bounds",None)
        case[VAR].attrs["temporal_semantics"]="instantaneous"
        coords = MID
        date=STAMP
        a,b=op("A",upstream),op("B","fusion.idw","A")
        prep={}
        change=lambda source: rewrite(source)
        nodes=(a,)
    else:
        case=data("2025-06-01",42,"application").assign_attrs(source_role="simulation")
        old=data("2022-01-01",730,"historical_simulation").assign_attrs(source_role="simulation")
        obs=data("2022-01-01",730,"historical_simulation").assign_attrs(
            source_id="independent-earlier-bias-reference",source_role="measured",
            ecodata_resource_role="training_reference",ecodata_resource_provenance="measured")
        t=np.arange(730)[:,None,None]; i,j=np.indices((len(LAT),len(LON)))
        obs[VAR].values[:]=283.9+.8*np.sin(t*.29+0.15)+.21*np.cos(t*.11)+.015*t+.33*i+.12*j
        prep=dict(historical_simulation=old[VAR].assign_attrs(split="train"),
                  training_reference=obs[VAR].assign_attrs(split="train"),calibration_source_id=SIM)
        date=case.time.values[7]
        coords=(LAT, LON)
        a=op("A",upstream,nquantiles=10,adjustment_kind="+")
        choice=op("choose","bridge.select_time","A",timestamps=[str(date)])
        b=op("B","fusion.idw","choose")
        nodes=(a,choice)
        def change(source):
            d=source.copy(deep=True);d[VAR].values[7,1:4,1:4]+=2.6
            return d
    lo=np.asarray(coords[1]);la=np.asarray(coords[0])
    fraction=np.asarray([.05,.21,.83,.67,.42,.58,.75])
    train=pd.DataFrame(dict(latitude=la[0]+(la[-1]-la[0])*fraction,
            longitude=lo[0]+(lo[-1]-lo[0])*fraction[[2,1,3,0,5,6,4]],
            station_id=[f"independent-b-sensor-{i}" for i in range(7)],value=[285.1,286.2,287.3,284.1,285.2,288.3,286.],
            time=pd.Timestamp(date),unit="K",variable="air_temperature",split="train",qc_flag="VALID"))
    train.attrs.update(source_role="measured",source_id="separate-contemporaneous-temperature-network",
                       time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(context(case,coords,parameters={**prep,"observation_crs":"EPSG:4326"}),observations=train)
    stage=field(c,*nodes)
    changed_context=put(c,change(case))
    moved_a=field(changed_context,*nodes)
    a_move=float(abs(moved_a[VAR]-stage[VAR]).max()); assert a_move>.4
    answer=field(c,*nodes,b)
    output_changed_a=field(changed_context,*nodes,b)
    np.testing.assert_allclose(output_changed_a[VAR],answer[VAR],rtol=0,atol=0)
    moved=train.assign(value=train.value+1.3);moved.attrs=train.attrs
    shifted_b=field(replace(c,observations=moved),*nodes,b)
    np.testing.assert_allclose(shifted_b[VAR]-answer[VAR],1.3,rtol=0,atol=1e-10)
    if upstream=="spatial.nearest":
        assert answer.time.values==date
    else:
        # The selected daily calibration interval is a geometry locator, not
        # evidence that actual IDW estimates are daily means or share its bounds.
        assert "time" not in answer.coords and "time_bounds" not in answer
    with pytest.raises(ValueError,match="epoch differ"):
        actual(replace(c,observations=train.assign(time=train.time+pd.Timedelta(minutes=17))),*nodes,b)
    with pytest.raises(ValueError,match="观测|observations"):
        actual(replace(c,observations=None),*nodes,b)
    netcdf(stage,VAR);netcdf(answer,VAR)
    witness(original_id,A_changed=a_move,A_only_output=0.,independent_B_values_delta=1.3,
            NETCDF=True,geometry_only=True,wrong_utc_rejected=True,
            independent_observation_utc_written="time" in answer.coords)


@pytest.mark.parametrize("original_id,upstream",[
    ("02-015","raster_task.station.metpy_linear"),
    ("02-055","raster_task.spatial.bilinear"),
])
def test_desktop_finds_both_declared_geometry_sources_and_reads_back_model_product(tmp_path,original_id,upstream):
    from io import BytesIO
    from ecodata.desktop.field_workflows import selected_result, verify
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    d=attrs(areal("point_estimate")).drop_vars("time_bounds")
    d.time.attrs.pop("bounds",None)
    d[VAR].attrs["temporal_semantics"]="instantaneous"
    mid=(MID[0],(*MID[1][:-1],-104.40))
    delta=[]
    for label,raw in (("current",d),("A-only",rewrite(d)),("geometry-field-values-ignored",d)):
        folder=tmp_path/label;folder.mkdir()
        raw.to_netcdf(folder/"weather.nc")
        for role,axes in (("target_grid",mid),(ROLE,QUERY)):
            file=target(axes,STAMP).assign_attrs(
                source_id="original-geometric-"+role,ecodata_resource_role=role,
                ecodata_resource_provenance="geometry",ecodata_resource_for=d.attrs["source_id"],
                ecodata_resource_variable=VAR,split="development")
            cover = np.full((len(axes[0]),len(axes[1])), 91. if label=="geometry-field-values-ignored" else 1.)
            file["footprint"]=xr.DataArray(cover,dims=("lat","lon"),attrs={"units":"1"})
            file.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};checked={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="weather.nc" else "footprint"
            for j,f in enumerate(row["fields"],1):
                if f["name"]!=name:
                    continue
                fieldid=f"D{i}.F{j}"
                ids[row["name"]]=fieldid
                checked[fieldid]=dict(variable_name=name)
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["weather.nc"]]},dict(target_unit="K"),checked)
        include_training_resources(scan,protocol,checked)
        g=graph(op("A",upstream,ids["weather.nc"]),op("B",IDW,"A"))
        row=field_workflow_option(dict(graph=g),dict(id="automatic-two-issued-raster-targets",field_workflow_protocol=protocol))
        assert row["resource_bindings"]=={"target_grid":ids["target_grid.nc"],ROLE:ids[ROLE+".nc"]}
        assert {entry["role"] for entry in row["automatic_connections"]}=={"target_grid",ROLE}
        if label=="current":
            from copy import deepcopy
            duplicate=deepcopy(protocol)
            source2=deepcopy(next(source for source in duplicate["sources"] if source.get("resource_role")==ROLE))
            source2.update(id=f"source:{len(duplicate['sources'])}",field_id="D99.F1")
            duplicate["sources"].append(source2);duplicate["source_count"]+=1
            with pytest.raises(ValueError,match="More than one"):
                field_workflow_option(dict(graph=g),dict(id="ambiguous-geom",field_workflow_protocol=duplicate))
        verify(scan,[row])
        assert row["field_trial_passed"],row["field_trials"]
        selected=selected_result(scan,row)
        checked_product,=selected["original_report"]
        assert checked_product["output_read_back"]
        assert [node["algorithm"] for node in checked_product["executed_graph"]["nodes"]]==[upstream,IDW]
        with xr.open_dataset(BytesIO(selected["files"][0][1])) as got:
            np.testing.assert_array_equal(got.lat,QUERY[0])
            np.testing.assert_array_equal(got.lon,QUERY[1])
            np.testing.assert_array_equal(got.time,STAMP)
            assert got[VAR].attrs["source_role"]=="model_estimate"
            assert np.isfinite(got[VAR]).all()
            delta.append(got[VAR].values.copy())
    np.testing.assert_array_equal(delta[0],delta[2])
    response=float(np.max(np.abs(delta[0]-delta[1])))
    assert response>.2
    witness(original_id,desktop_development=True,automatic_target_bindings=2,actual_A_only=response,
            NETCDF=True,DeepSeek_proposed=False,formal_scoring_not_claimed=True,
            ambiguity_refused=True,geometry_payload_values_inert=True)
