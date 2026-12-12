"""Numeric causality on two-stage raster and multi-source graph routes."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as


VAR = "temperature"
CLOCK = np.datetime64("2024-02-29T10:00:00", "ns")
IDW = "raster_task.fusion.idw"
METPY = "raster_task.station.metpy_linear"
MIX = "fusion.primary_weighted_mean"
CUBIC = "spatial.xarray_cubic"


def raster(source, lat, lon, offset=0.0):
    y, x = np.meshgrid(np.asarray(lat) - 31, np.asarray(lon) + 106, indexing="ij")
    field = 281 + .5 * y + .9 * x + .3 * x * y + .4 * x * x + offset
    return xr.Dataset(
        {VAR: (("lat", "lon"), field, dict(units="K", physical_variable="air_temperature",
              spatial_semantics="point_estimate", temporal_semantics="instantaneous", data_kind="continuous"))},
        coords=dict(lat=lat, lon=lon, time=xr.DataArray(CLOCK, attrs={"timezone": "UTC"})),
        attrs=dict(source_id=source, source_role="model_estimate", crs="EPSG:4326", time_basis="UTC"),
    )


def graph(*steps):
    nodes = [dict(id=name, algorithm=operation, parents=parents, parameters=params)
             for name, operation, parents, params in steps]
    return dict(nodes=nodes, output=nodes[-1]["id"])


def run(reg, ctx, g, *, quality=False):
    if quality:
        result = UnifiedAlgorithmPipeline(reg).run_graph(ctx, g, auto_bridge=False, allow_method_replanning=False)
        assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
        out, trace = result.data.dataset, result.report["trace"]
    else:
        out, trace = execute_field_graph(g, reg, ctx, auto_bridge=False)
    assert [(r["operation"],r["status"]) for r in trace if r["operation"] in
            {n["algorithm"] for n in g["nodes"]}] == [(n["algorithm"], "PASS") for n in g["nodes"]]
    return out


def exported(out, lat, lon):
    np.testing.assert_array_equal(out.lat, lat)
    np.testing.assert_array_equal(out.lon, lon)
    assert out.time.values == CLOCK and out[VAR].attrs["units"] == "K"
    assert out[VAR].attrs["spatial_semantics"] == "point_estimate" and np.isfinite(out[VAR]).all()
    content, _, _ = export_dataset_as(out, "product", "NetCDF", VAR)
    with xr.open_dataset(BytesIO(content)) as recovered:
        xr.testing.assert_equal(out, recovered)


@pytest.mark.parametrize("b", [pytest.param(IDW, id="70"), pytest.param(METPY, id="15")])
def test_weighted_field_materially_reaches_raster_interpolation(b):
    r = platform_registry()
    lat = np.linspace(31, 33, 5)
    lon = np.linspace(-106, -104, 5)
    s = [raster("run-a", lat, lon), raster("run-b", lat, lon, 2)]
    target = ((31.31, 31.63, 32.07, 32.57), (-105.73, -105.19, -104.77, -104.37))
    spec = ("a", MIX, ["source:0", "source:1"], {"primary_index":0, "primary_share":.7})
    full = graph(spec, ("b", b, ["a"], {}))
    def ctx(fields, destination=target):
        return AlgorithmContext(tuple(map(EcoDataBundle, fields)), VAR, "continuous", *destination,
                                model_constraints={"unit":"K"})
    result = run(r, ctx(s), full, quality=True)
    exported(result, *target)
    a = run(r, ctx(s), graph(spec))
    assert a.time.values == CLOCK
    np.testing.assert_allclose(a[VAR], .7*s[0][VAR].values + .3*s[1][VAR].values)
    for index, share in enumerate((.7,.3)):
        perturbed = [i.copy(deep=True) for i in s]
        perturbed[index][VAR].values[:] += 1.25
        changed = run(r, ctx(perturbed), full)
        np.testing.assert_allclose(changed[VAR] - result[VAR], 1.25*share, atol=1e-11)
    # Same-grid A does not become new information merely because B has been requested.
    with pytest.raises(DAGError) as exc:
        execute_field_graph(full, r, ctx(s,(tuple(lat),tuple(lon))), auto_bridge=False)
    assert exc.value.details["kind"] in {"no_new_information","input_contract"}
    assert "no new information" in str(exc.value).lower() or exc.value.details["kind"] == "no_new_information"


def test_cubic_on_real_intermediate_grid_then_idw_to_requested_distinct_grid():
    r = platform_registry()
    raw = raster("run-cubic", np.linspace(31,33,6), np.linspace(-106,-104,6))
    first = xr.Dataset(coords={"lat":np.linspace(31.1,32.9,7),"lon":np.linspace(-105.9,-104.1,7)}, attrs={"crs":"EPSG:4326"})
    target = ((31.28,31.74,32.36,32.72),(-105.73,-105.31,-104.67,-104.28))
    base = AlgorithmContext((EcoDataBundle(raw),), VAR, "continuous", *target,
                            parameters={"target_grid":first},model_constraints={"unit":"K"})
    spec = ("a", CUBIC, ["source:0"], {})
    full = graph(spec, ("b", IDW, ["a"], {}))
    a = run(r, base, graph(spec))
    exported(a, first.lat.values, first.lon.values)
    out = run(r, base, full, quality=True)
    exported(out, *target)
    local = replace(base, sources=(EcoDataBundle(a),))
    controlled = graph(("b", IDW, ["source:0"], {}))
    xr.testing.assert_equal(out[VAR], run(r, local, controlled)[VAR])
    changed = a.copy(deep=True)
    changed[VAR].values[2:5,2:5] += 2
    alternate = run(r, replace(local,sources=(EcoDataBundle(changed),)), controlled)
    assert float(abs(alternate[VAR]-out[VAR]).max()) > .2


@pytest.mark.parametrize("a", [pytest.param("raster_task.pchip", id="48"), pytest.param(METPY, id="78")])
def test_point_proxy_to_weighted_same_support_independent_snapshot(a):
    r = platform_registry()
    target = ((31.31, 31.63, 32.07, 32.57), (-105.73, -105.19, -104.77, -104.37))
    first = raster("native-finer-source", np.linspace(31,33,6), np.linspace(-106,-104,6))
    second = raster("independent-target-grid", list(target[0]), list(target[1]), 3)
    ctx = AlgorithmContext((EcoDataBundle(first), EcoDataBundle(second)), VAR, "continuous",
                           *target, model_constraints={"unit":"K"})
    step = ("a", a, ["source:0"], {})
    spec = graph(step, ("b", MIX, ["a","source:1"], {"primary_index":0, "primary_share":.8}))
    a_out = run(r, ctx, graph(step))
    out = run(r, ctx, spec, quality=True)
    exported(out, *target)
    np.testing.assert_allclose(out[VAR], .8*a_out[VAR].values+.2*second[VAR].values, atol=1e-11)
    altered = first.copy(deep=True)
    altered[VAR].values[1:5,1:5] += .7
    check = replace(ctx, sources=(EcoDataBundle(altered), EcoDataBundle(second)))
    changed_a = run(r,check,graph(step))
    changed_b = run(r,check,spec)
    np.testing.assert_allclose(changed_b[VAR]-out[VAR], .8*(changed_a[VAR]-a_out[VAR]), atol=1e-10)
    assert float(abs(changed_b[VAR]-out[VAR]).max())>.2
    mislabelled = second.copy(deep=True)
    mislabelled[VAR].attrs["spatial_semantics"]="cell_mean"
    with pytest.raises(DAGError,match="Incompatible source semantics"):
        execute_field_graph(spec,r,replace(ctx,sources=(EcoDataBundle(first),EcoDataBundle(mislabelled))))


def test_real_unit_conversion_unlocks_independent_coarse_constraints():
    r = platform_registry()
    fine = np.arange(.25, 2, .5)
    coarse = [.5, 1.5]
    related = raster("model-fine-raw", fine, fine)
    # Measured calibration tile on genuinely larger cells, with same verified UTC epoch.
    values = np.asarray([[282., 285.], [279., 287.]])
    fine_c = np.linspace(7,15,16).reshape(4,4)
    related[VAR].values[:] = fine_c
    related[VAR].attrs.update(units="degC", spatial_semantics="cell_mean")
    measured = raster("independent-area-sensor", coarse, coarse)
    measured[VAR].values[:] = values
    measured[VAR].attrs["spatial_semantics"] = "cell_mean"
    measured.attrs["source_role"] = "measured"
    ctx = AlgorithmContext((EcoDataBundle(related),), VAR, "continuous", tuple(fine), tuple(fine),
            parameters={"coarse_reference":measured},
            model_constraints={"unit":"degC","output_unit":"K"})
    first = ("a", "units.harmonize", ["source:0"], {"target_unit":"K"})
    b = "raster_task.coarse_consistency"
    g = graph(first,("b",b,["a"],{}))
    out = run(r, ctx, g, quality=True)
    # The area kernel weights latitude cells by their spherical area.
    from ecodata.algorithms.raster_reconstruction_task import overlap_weights
    yl = overlap_weights(np.arange(5)*.5,[0,1,2],latitude=True)
    xl = overlap_weights(np.arange(5)*.5,[0,1,2])
    assert out.time.values == CLOCK and out[VAR].attrs["units"] == "K"
    assert out[VAR].attrs["spatial_semantics"] == "cell_mean"
    np.testing.assert_allclose(yl @ out[VAR].values @ xl.toarray().T,values,atol=1e-5)
    content, _, _ = export_dataset_as(out,"coarse_constrained","NetCDF",VAR)
    with xr.open_dataset(BytesIO(content)) as opened:
        xr.testing.assert_equal(out,opened)
    perturb = related.copy(deep=True)
    perturb[VAR].values[0,0] += 3.
    changed = run(r,replace(ctx,sources=(EcoDataBundle(perturb),)),g)
    assert float(abs(changed[VAR]-out[VAR]).max()) > 1
    np.testing.assert_allclose(yl @ changed[VAR].values @ xl.toarray().T,values,atol=1e-5)
    alternate_ref = measured.copy(deep=True)
    alternate_ref[VAR].values[0,0] += 2
    second = run(r,replace(ctx,parameters={"coarse_reference":alternate_ref}),g)
    np.testing.assert_allclose(yl @ second[VAR].values @ xl.toarray().T,alternate_ref[VAR].values,atol=1e-5)
    bad = measured.assign_attrs(split="acceptance")
    with pytest.raises(DAGError,match="Locked scoring observations"):
        execute_field_graph(g,r,replace(ctx,parameters={"coarse_reference":bad}),auto_bridge=False)
    already_kelvin = run(r,ctx,graph(first)).assign_attrs(algorithm_id="units.harmonize", verified_unit_conversion="K")
    with pytest.raises(DAGError,match="matching declared units"):
        execute_field_graph(graph(("b",b,["source:0"],{})),r,
                            replace(ctx,sources=(EcoDataBundle(already_kelvin),)),auto_bridge=False)


def test_weighted_fields_cannot_mix_different_single_snapshot_times_or_drop_evidence():
    r = platform_registry()
    axes = [31.,32.,33.]
    longitude = [-105.,-104.,-103.]
    a, b = raster("left",axes,longitude), raster("right",axes,longitude,4.)
    def exercise(other):
        ctx=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(other)),VAR,"continuous",
                             model_constraints={"unit":"K"})
        declared=graph(("mix",MIX,["source:0","source:1"],{"primary_index":0,"primary_share":.7}))
        return execute_field_graph(declared,r,ctx,auto_bridge=False)[0]
    assert exercise(b).time.values == CLOCK
    with pytest.raises(DAGError,match="same actual scalar time"):
        exercise(b.assign_coords(time=b.time + np.timedelta64(1,"h")))
    with pytest.raises(DAGError,match="same actual scalar time"):
        exercise(b.drop_vars("time"))
    with pytest.raises(DAGError,match="same actual scalar time"):
        exercise(b.assign_coords(time=np.datetime64("NaT","ns")))


def test_weighted_snapshots_respect_declared_scalar_area_sampling_intervals():
    r = platform_registry()
    axes = [31.,32.,33.]
    longitude = [-105.,-104.,-103.]
    def sample(name, end):
        d = raster(name,axes,longitude)
        d[VAR].attrs["temporal_semantics"]="interval_mean"
        d["time_bounds"]=("bnds", [CLOCK,CLOCK+np.timedelta64(end,"h")])
        d.time.attrs["bounds"]="time_bounds"
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2024-02-29"
        return d
    def exec_pair(other):
        ctx = AlgorithmContext((EcoDataBundle(sample("a",1)), EcoDataBundle(other)), VAR, "continuous")
        return execute_field_graph(graph(("mix",MIX,["source:0","source:1"],
                                          {"primary_index":0,"primary_share":.55})),r,ctx,auto_bridge=False)[0]
    good=sample("b",1)
    xr.testing.assert_equal(exec_pair(good).time_bounds,good.time_bounds)
    with pytest.raises(DAGError,match="scalar time interval"):
        exec_pair(sample("b",2))
    with pytest.raises(DAGError,match="scalar time interval"):
        exec_pair(good.drop_vars("time_bounds"))
    with pytest.raises(DAGError,match="clock declarations"):
        misleading = good.copy(deep=True)
        misleading.time.attrs["timezone"]="UTC+08:00"
        exec_pair(misleading)


def test_weighted_real_holes_are_recovered_by_nearest_grid_not_identity():
    r = platform_registry()
    lat = list(np.linspace(31,33,5))
    lon = list(np.linspace(-106,-104,5))
    t = CLOCK + np.arange(3).astype("timedelta64[h]")
    def series(name, offset):
        base = raster(name,lat,lon,offset).drop_vars("time").expand_dims(time=t)
        base[VAR].data = base[VAR].values.copy()
        base.time.attrs["timezone"]="UTC"
        base[VAR].values[1,2,2]=np.nan # Actual unavailable cell in both source tiles.
        return base
    left,right = series("left-background",0),series("right-background",4)
    ctx=AlgorithmContext((EcoDataBundle(left),EcoDataBundle(right)),VAR,"continuous",tuple(lat),tuple(lon),
                         model_constraints={"unit":"K"})
    a=("a",MIX,["source:0","source:1"],{"primary_index":0,"primary_share":.7})
    b=("b","reconstruction.grid_gap_nearest",["a"],{"grid_gap_recovery":True})
    parent=run(r,ctx,graph(a))
    assert np.isnan(parent[VAR].values[1,2,2])
    out=run(r,ctx,graph(a,b),quality=True)
    keep=np.isfinite(parent[VAR].values)
    np.testing.assert_equal(out[VAR].values[keep],parent[VAR].values[keep])
    assert np.isfinite(out[VAR]).all() and int((~keep).sum())==1
    # Prove this filled cell depends on actual A data, not merely pass-through.
    changed = left.copy(deep=True)
    changed[VAR].values[keep] += 2.0
    rerun=run(r,replace(ctx,sources=(EcoDataBundle(changed),EcoDataBundle(right))),graph(a,b))
    assert rerun[VAR].values[1,2,2]-out[VAR].values[1,2,2] == pytest.approx(1.4)
    content, _, _ = export_dataset_as(out,"gap_filled","NetCDF",VAR)
    with xr.open_dataset(BytesIO(content)) as opened:
        xr.testing.assert_equal(out,opened)


def test_weighted_daily_precipitation_then_nearest_fills_one_genuine_station_gap():
    r = platform_registry()
    var="precipitation"
    t=np.datetime64("2024-01-01T00:00:00","ns")+np.arange(8).astype("timedelta64[D]")
    marks=dict(units="mm/day", physical_variable="precipitation_amount",
               spatial_semantics="point", temporal_semantics="accumulation",data_kind="continuous")
    def series(name, values):
        d = xr.Dataset({var:(("time","lat","lon"),np.array(values,dtype=float)[:,None,None],marks),
                        "time_bounds":(("time","bnds"),np.column_stack([t,t+np.timedelta64(1,"D")]))},
                        coords={"time":t,"lat":[31.25],"lon":[-104.75]},
                        attrs={"source_id":name,"source_role":"model_estimate","time_basis":"UTC",
                               "crs":"EPSG:4326","station_id":"P-B06"})
        d.time.attrs.update(timezone="UTC",bounds="time_bounds")
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2024-01-01"
        return d
    left=series("east-model",[1.,2.,3.,np.nan,8.,8.,7.,6.])
    right=series("west-model",[1.,4.,5.,np.nan,7.,7.,5.,4.])
    ctx=AlgorithmContext((EcoDataBundle(left),EcoDataBundle(right)),var,"continuous",
                         (31.25,),(-104.75,),model_constraints={"unit":"mm/day"})
    a = ("a", MIX, ["source:0","source:1"], {"primary_index":0,"primary_share":.7})
    chain=graph(a,("b","reconstruction.daily_nearest",["a"],{"max_gap_days":1}))
    parent=run(r,ctx,graph(a))
    assert np.isnan(parent[var].values[3,0,0])
    result=run(r,ctx,chain,quality=True)
    assert np.isfinite(result[var]).all()
    keep=np.isfinite(parent[var])
    np.testing.assert_equal(result[var].values[keep],parent[var].values[keep])
    assert result[var].values[3,0,0]==pytest.approx(parent[var].values[2,0,0])
    changed=left.copy(deep=True)
    changed[var].values[2,0,0]+=2
    alternate=run(r,replace(ctx,sources=(EcoDataBundle(changed),EcoDataBundle(right))),chain)
    assert alternate[var].values[3,0,0]-result[var].values[3,0,0]==pytest.approx(1.4)
    raw, _, _ = export_dataset_as(result,"station_gap","NetCDF",var)
    with xr.open_dataset(BytesIO(raw)) as opened:
        xr.testing.assert_equal(result,opened)
        xr.testing.assert_equal(left.time_bounds,opened.time_bounds)


def test_spatial_nearest_into_real_kelvin_to_celsius_conversion():
    r=platform_registry()
    source=raster("forecast-home", list(np.linspace(31,33,5)), list(np.linspace(-106,-104,5)))
    target=((31.25,31.8,32.25,32.75),(-105.8,-105.3,-104.8,-104.3))
    ctx=AlgorithmContext((EcoDataBundle(source),), VAR, "continuous", *target,
                         model_constraints={"unit":"K","output_unit":"degC"})
    a=("a","spatial.nearest",["source:0"],{})
    chain=graph(a,("b","units.harmonize",["a"],{"target_unit":"degC"}))
    out=run(r,ctx,chain,quality=True)
    parent=run(r,ctx,graph(a))
    np.testing.assert_allclose(out[VAR],parent[VAR].values-273.15,atol=1e-10)
    assert out[VAR].attrs["units"]=="degC"
    changed=source.copy(deep=True)
    changed[VAR].values[2:4,2:4] += 2
    answer=run(r,replace(ctx,sources=(EcoDataBundle(changed),)),chain)
    assert float(abs(answer[VAR]-out[VAR]).max())>1.8
    raw,_,_=export_dataset_as(out,"nearest_celsius","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as check:
        xr.testing.assert_equal(out,check)
