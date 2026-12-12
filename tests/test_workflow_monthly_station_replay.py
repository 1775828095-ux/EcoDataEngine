"""Test complete, independently fitted monthly-ratio background with a measured station gap."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

VAR="precip"
A_MONTHLY="bias.prior_series_monthly_ratio"
GRID="same-precip-grid-v1"
GAUGE="independent-gauge-data-v1"
SITE="station-P-17"
LAT=(30.0,30.5,31.0)
LON=(110.0,110.5,111.0)
BASE=np.linspace(1.0,2.1,12)


def rain(clock, values, *, grid=True, source=None, measured=False, role=None, link=None, right=False):
    lat,lon=(LAT,LON) if grid else ((LAT[1],),(LON[1],))
    field=np.broadcast_to(np.asarray(values,float)[:,None,None],(len(clock),len(lat),len(lon))).copy()
    attrs=dict(crs="EPSG:4326", time_basis="UTC", source_id=source or (GRID if grid else GAUGE),
               source_role="measured" if measured else "simulation")
    if not grid:
        attrs["station_id"]=SITE
    else:
        attrs["entity_id"]="same-precip-grid"
    if role:
        attrs.update(ecodata_resource_role=role,ecodata_resource_for=link,ecodata_resource_variable=VAR)
    if role in {"historical_simulation","training_reference"}:
        attrs.update(split="train",training_end=str(clock[-1].date()))
    ds=xr.Dataset({VAR:(("time","lat","lon"),field,dict(
        units="mm/day",physical_variable="precipitation_amount",physical_definition="daily water-equivalent depth",
        temporal_semantics="accumulation",spatial_semantics="grid_estimate" if grid else "point",
        data_kind="continuous"))},coords=dict(time=clock+pd.Timedelta(days=1) if right else clock,lat=list(lat),lon=list(lon)),attrs=attrs)
    ds["time_bounds"]=(("time","bounds"),np.stack([clock.values,(clock+pd.Timedelta(days=1)).values],axis=1))
    ds.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 1990-01-01"
    ds.lat.attrs.update(standard_name="latitude",units="degrees_north")
    ds.lon.attrs.update(standard_name="longitude",units="degrees_east")
    return ds


def older_fixed_state(end="1997-12-31", reshape=None, change=None):
    # Published fixture coefficients were computed before B history from its own
    # older same-support matched train cohort, not from contemporary station values.
    t=pd.date_range("1997-01-01","1997-12-31",freq="D")
    sim=(1+np.arange(len(t))%11).astype(float)
    ref=sim*BASE[t.month-1]
    factors=np.array([ref[t.month==m].sum()/sim[t.month==m].sum() for m in range(1,13)])
    if change is not None:
        factors=change(factors)
    return xr.Dataset({"monthly_ratio":("month", factors)},
        coords={"month":np.arange(1,13) if reshape is None else reshape},attrs=dict(
            ecodata_resource_role="state",ecodata_resource_for=GRID,ecodata_resource_variable=VAR,
            calibration_source_id=GRID,retained_entity_id="same-precip-grid",split="train",
            training_end=end,unit="mm/day"))


def branch(nodes):
    return dict(nodes=[dict(id=node,algorithm=op,parents=parents,parameters=params)
                       for node,op,parents,params in nodes],output=nodes[-1][0])


def output_report(report, identifier):
    return next(e["outputs"]["field"]["metadata"]["report"] for e in report["trace"] if e["operation"]==identifier)


def checked_desktop(folder, items, graph, variable):
    folder.mkdir()
    for name,value,_ in items:
        value.to_netcdf(folder/name)
    scan,_=Scanner().scan(folder)
    wanted={name:field for name,_,field in items}
    ids={row["name"]:next(f"D{i}.F{j}" for j,item in enumerate(row["fields"],1) if item["name"]==wanted[row["name"]])
         for i,row in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    for row in graph["nodes"]:
        row["parents"]=[ids.get(p,p) for p in row["parents"]]
    row=field_workflow_option(dict(graph=graph,variable=variable),
                             dict(id="frozen-batch002-station-witness",field_workflow_protocol=protocol))
    verify(scan,[row])
    if not row.get("field_trial_passed"):
        raise ValueError(str(row["field_trials"][-1]["failure"]))
    delivered=selected_result(scan,row)
    report,=delivered["original_report"]
    assert report["output_read_back"] and report["quality"]=="QUALITY_ACCEPTED" and "formal_acceptance" not in report
    (_,payload),=delivered["files"]
    with xr.open_dataset(BytesIO(payload)) as ds:
        return ds.load(),report


def case38(folder, *, shift=0., end="1997-12-31", independent_wrong=False, bad_month=False, right=False):
    early=pd.date_range("1999-01-01","1999-12-31",freq="D")
    current=pd.date_range("2001-01-01","2001-04-30",freq="D")
    before=(3+np.arange(len(early))%11).astype(float)
    observed=(8+np.arange(len(current))%13).astype(float)
    observed[[30,58,95]]=np.nan
    today=(5+np.arange(len(current))%13+shift).astype(float)
    b_adjustment=1.4+early.month.to_numpy()/30.
    data=[
        ("a-current-grid.nc",rain(current,today,right=right),VAR),
        ("b-current-gauge.nc",rain(current,observed,grid=False,measured=True,role="observations",link=GRID,right=right),VAR),
        ("c-a-historical-fixed-state.nc",older_fixed_state(end,reshape=np.arange(12) if bad_month else None),"monthly_ratio"),
        ("d-grid-history.nc",rain(early,before,role="historical_simulation",link=GRID,right=right),VAR),
        ("e-gauge-history.nc",rain(early,before*BASE[early.month-1]*b_adjustment,grid=False,measured=True,
                                  role="training_reference",link=GAUGE,right=right).assign_attrs(
                                      station_id="wrong-gauge" if independent_wrong else SITE),VAR),
    ]
    graph=branch([("upstream",A_MONTHLY,["a-current-grid.nc"],{}),
                  ("downstream","fusion.station_grid_monthly_ratio",["upstream"],{})])
    ds,report=checked_desktop(folder,data,graph,VAR)
    actual=ds[VAR].values[:,0,0]
    found=output_report(report,"fusion.station_grid_monthly_ratio")
    expected=today*BASE[current.month-1]*(1.4+current.month.to_numpy()/30.)
    holes=~np.isfinite(observed)
    np.testing.assert_allclose(actual[holes],expected[holes])
    np.testing.assert_array_equal(actual[~holes],observed[~holes])
    np.testing.assert_array_equal(ds[VAR+"__recovered"].values[:,0,0],holes)
    np.testing.assert_array_equal(ds.time_bounds,rain(current,today).time_bounds)
    np.testing.assert_allclose(found["coefficients"]["monthly_ratio"],1.4+np.arange(1,13)/30.)
    assert found["historical_replay"]["operations"]==[A_MONTHLY] and not found["reference_used"]
    return dict(result="verified whole desktop graph", trace=[n["algorithm"] for n in report["public_executed_graph"]["nodes"]],
                filled_days=3, fitted_pairs=found["training_pairs"], recovered=actual[holes].tolist(), measured_values_unchanged=True,
                relative_B_fit=found["coefficients"]["monthly_ratio"], explicit_older_A_state=report["resource_bindings"]["fitted_state"],
                method="replay current A on earlier original model, then re-fit B against distinct measured gauge history",
                formal_accuracy_score=False)



def test_older_monthly_state_automatically_binds_and_preserves_independent_measurements(tmp_path):
    base = case38(tmp_path / "base")
    altered = case38(tmp_path / "altered", shift=0.75)
    assert base["explicit_older_A_state"] and base["fitted_pairs"] == 365
    assert base["measured_values_unchanged"] and base["filled_days"] == 3
    assert np.all(np.asarray(altered["recovered"]) > np.asarray(base["recovered"]))


@pytest.mark.parametrize(("options", "reason"), [
    ({"end": "1999-02-01"}, "predate both"),
    ({"independent_wrong": True}, "different physical station"),
    ({"bad_month": True}, "12 real months"),
    ({"right": True}, "left-labelled daily interval"),
])
def test_monthly_replay_fails_with_inconsistent_independent_history(tmp_path, options, reason):
    with pytest.raises(ValueError, match=reason):
        case38(tmp_path / "case", **options)
