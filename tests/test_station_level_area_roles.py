"""Complete genuine stations and soundings must keep physical support roles."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_workflow_spatial_gap49 import (CAL_POINTS, COARSE, FINE, KRIGE_POINTS, METADATA, REG,
                                            STATION_OPTS, TIME, ctx, grid, stations, time_stamp)


def test_regression_station_grid_cannot_inherit_measured_area_geometry_metadata():
    raw=time_stamp(grid(FINE)).assign_attrs(source_role="measured",spatial_semantics="cell_mean",
                                                ecodata_resource_provenance="measured")
    raw.x.attrs.update(source_role="measured",ecodata_resource_provenance="measured")
    cov=grid((0.,1.,2.)).assign_attrs(source_id="independent-terrain")
    cov.x.attrs.update(units="m",physical_variable="surface_altitude")
    train=stations(KRIGE_POINTS)
    context=ctx(raw,observations=train,auxiliaries=(cov,),parameters=STATION_OPTS)
    fitted=REG.get("station.pykrige_regression").run(context)
    values=fitted.data.dataset
    assert fitted.report["auxiliary_used"] and np.isfinite(values.x).all()
    for attrs in (values.x.attrs,values.attrs):
        assert attrs["spatial_semantics"]=="point_estimate"
        assert attrs["source_role"]==attrs["ecodata_resource_provenance"]=="model_estimate"
    coarse=time_stamp(grid(COARSE,shift=2))
    q=replace(context,parameters=dict(STATION_OPTS,coarse_reference=coarse))
    a=operation("regression","station.pykrige_regression",["source:0"])
    b=operation("constraint","raster_task.coarse_consistency",["regression"])
    with pytest.raises(DAGError,match="same declared physical variable, unit and pixel support"):
        run(q,a,b)
    good=run(q,dict(b,parents=["source:0"]))
    assert good.x.attrs["spatial_semantics"]=="cell_mean"
    # Each subcell spans the same longitude, but the two latitude rows
    # have different spherical area. Verify independent actual cell weights.
    weights=np.diff(np.sin(np.deg2rad(np.arange(5)/2.))).reshape(2,2)
    averages=(good.x.values.reshape(2,2,2,2).mean(axis=3)*weights[:,:,None]).sum(axis=1)
    np.testing.assert_allclose(averages/weights.sum(axis=1)[:,None],coarse.x,atol=2e-5)


def test_real_selected_level_kriging_points_do_not_satisfy_qp_coarse_area():
    raw=time_stamp(grid(COARSE,shift=4))
    native=ctx(raw,target=COARSE,observations=stations(KRIGE_POINTS),
        parameters=dict(STATION_OPTS,target_z=[150.,350.],vertical_unit="m"))
    a=operation("krige","station.pykrige_universal3d",["source:0"])
    pred=run(native,a)
    assert pred.x.dims==("z","lat","lon") and pred.z.attrs["units"]=="m"
    assert abs(pred.x.sel(z=350.)-pred.x.sel(z=150.)).max().item()>0
    gauges=stations(CAL_POINTS,prefix="independent-B").assign(z=350.)
    gauges.attrs.update(source_id="true-independent-gauges",vertical_unit="m")
    data=replace(native,target_lat=FINE,target_lon=FINE,observations=gauges)
    b=operation("qp","downscale.qp",["source:0"])
    with pytest.raises(DAGError,match="vertical layers need an explicitly selected"):
        run(replace(data,sources=(EcoDataBundle(pred),)),b)
    plane=pred.sel(z=350.)
    with pytest.raises(DAGError,match="actual areal coarse values"):
        run(replace(data,sources=(EcoDataBundle(plane),)),b)
    with pytest.raises(DAGError,match="same explicit physical level"):
        run(replace(data,sources=(EcoDataBundle(plane),),observations=gauges.assign(z=351.)),b)
    real=raw.assign_coords(z=xr.DataArray(350.,attrs={"units":"m"}))
    q=run(replace(data,sources=(EcoDataBundle(real),)),b)
    assert q.z.dims==() and q.z.item()==350.
    np.testing.assert_allclose(q.x.values.reshape(2,2,2,2).mean(axis=(1,3)),raw.x,atol=2e-5)


def test_pressure_selected_before_point_interpolation_is_kept_in_netcdf_and_multilevel_refused():
    yy,xx=np.meshgrid(np.linspace(0,2,6),np.linspace(0,2,6),indexing="ij")
    p=np.array((1000.,900.,800.))
    vals=10+3*yy.ravel()[None,:]+2*xx.ravel()[None,:]+.03*(p[:,None]-875.)
    raw=xr.Dataset({"x":(("pressure","point"),vals,dict(METADATA,spatial_semantics="point"))},
        coords={"pressure":xr.DataArray(p,dims="pressure",attrs={"standard_name":"air_pressure","units":"hPa"}),
                "point":np.arange(xx.size),"lat":("point",yy.ravel()),"lon":("point",xx.ravel()),
                "time":xr.DataArray(TIME,attrs={"timezone":"UTC"})},
        attrs={"crs":"EPSG:4326","time_basis":"UTC","source_id":"actual-synthetic-soundings"})
    c=ctx(raw)
    a=operation("level","vertical.metpy",["source:0"],vertical_coordinate="pressure",target_levels=[875.])
    b=operation("grid","bridge.points_to_grid",["level"],method="linear")
    out=run(c,a,b)
    assert out.x.attrs["spatial_semantics"]=="grid_estimate"
    product,_=artifact(out,"selected-level.nc","x")
    with xr.open_dataset(BytesIO(product[1])) as reopened:
        assert reopened.pressure.dims==() and reopened.pressure.item()==875.
        assert reopened.pressure.attrs["units"]=="hPa" and reopened.time.item()==TIME.item()
        np.testing.assert_allclose(reopened.x,10+3*np.asarray(FINE)[:,None]+2*np.asarray(FINE)[None,:])
    requested=dict(a,parameters=dict(a["parameters"],target_levels=[925.,875.]))
    with pytest.raises(DAGError,match="select exactly one declared physical level"):
        run(c,requested,b)
    missing_units=raw.copy(deep=True)
    missing_units.pressure.attrs.pop("units")
    with pytest.raises(DAGError,match="vertical unit"):
        run(replace(c,sources=(EcoDataBundle(missing_units),)),a,b)
