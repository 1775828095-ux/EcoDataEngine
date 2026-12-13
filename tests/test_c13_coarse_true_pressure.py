from dataclasses import replace
import json,os
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import swap
from test_fix50_cycle008_fusion_pairs import setup_native
from test_fix50_cycle010_fusion_pairs import saved
from test_remediation007_original_measured_areas import operators
A="raster_task.coarse_consistency";B="vertical.metpy"

@pytest.mark.parametrize("i",[0,1])
def test_actual_pressure_area_projection_then_vertical(i):
    c,origin,_,fine,coarse=setup_native("09-023",i); v=c.variable
    native=fine.copy(deep=True).assign_coords(time=origin.time)
    n,m=native.sizes["lat"],native.sizes["lon"]; j,k=np.indices((n,m))
    y,x=np.indices(coarse[v].shape)
    levels=np.array([930.,870.,795.])-17*i
    unit="hPa" if not i else "Pa"
    scale=100 if i else 1
    p=xr.DataArray(levels*scale,dims="pressure",attrs=dict(standard_name="air_pressure",units=unit))
    physical=dict(origin[v].attrs)
    a0=278.4+.62*j+.37*k+.08*j*k
    b0=coarse[v].values
    def make(d,label,role,values):
        d=d.assign_coords(pressure=p)
        d[v]=(("pressure","lat","lon"),values,{**physical,"source_role":role})
        return d.assign_attrs(source_id=label,source_role=role,time_basis="UTC")
    native=make(native,"true original application model pressure levels","simulation",
             np.stack([a0+.011*L+.19*np.sin(j+k+t) for t,L in enumerate(levels)]))
    coarse=make(coarse,"separate original independent coarse observed pressure-level area means","measured",
             np.stack([b0+.012*L+.054*np.cos(y+x+t) for t,L in enumerate(levels)]))
    ctx=replace(swap(c,native),parameters={"coarse_reference":coarse},target_lat=tuple(native.lat.values),target_lon=tuple(native.lon.values))
    target=float(.25*p.values[0]+.75*p.values[1])
    a=("A",A,["source:0"],{}); b=("B",B,["A"],dict(vertical_coordinate="pressure",target_levels=[target]))
    recipe=graph(a,b)
    if os.getenv("C13_SEALED")=="1":
        with pytest.raises((DAGError,ValueError)) as e:run(ctx,recipe)
        print(json.dumps(dict(original_id="12-042",variant=i,baseline=str(e.value))));return
    fusion=run(ctx,recipe);out=fusion.data.dataset
    assert backend_report(fusion,A)["actual_pressure_spherical_solves"]==3 and out.pressure.item()==target
    H=operators(native.isel(pressure=0,drop=True),coarse.isel(pressure=0,drop=True))
    def proj(t):
        f=native[v].values[t].ravel();g=coarse[v].values[t].ravel()
        return f+H.T@np.linalg.solve(H@H.T,g-H@f)
    np.testing.assert_allclose(out[v].values.ravel(),.25*proj(0)+.75*proj(1),rtol=0,atol=1e-8)
    nn=native.copy(deep=True);nn[v].values[1,2,2]+=1.21
    cc=coarse.copy(deep=True);cc[v].values[1,1,0]+=.43
    aa=run(swap(ctx,nn),recipe).data.dataset; bb=run(replace(ctx,parameters={"coarse_reference":cc}),recipe).data.dataset
    da=float(abs(aa[v]-out[v]).max()); db=float(abs(bb[v]-out[v]).max());assert min(da,db)>.08
    for junk in (coarse.assign_coords(pressure=coarse.pressure+9*scale),coarse.assign_attrs(source_role="forecast"),
                 coarse.assign_attrs(partition="holdout"),coarse.assign_coords(time=coarse.time+np.timedelta64(19,"m"))):
        with pytest.raises((DAGError,ValueError)):run(replace(ctx,parameters={"coarse_reference":junk}),recipe)
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);assert disk.pressure.attrs["units"]==unit
    err=float(np.max(abs(H@disk[v].values.ravel()-(.25*coarse[v].values[0]+.75*coarse[v].values[1]).ravel())))
    assert err<1e-7
    print(json.dumps(dict(original_id="12-042",variant=i,A_only=da,B_independent_measured_area=db,
          downstream_conservation=err,pressure=target,unit=unit,netcdf=True,entry="registered")))
