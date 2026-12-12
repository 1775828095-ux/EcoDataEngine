"""Select only an actual native pressure layer, keep the original physical area roles."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup
from test_batch053_monthly_xclim_detail_native_area import bounded


def test_033_only_existing_true_same_pressure_can_reach_native_area_detail():
    c,raw,t=detail_setup()
    r=c.parameters["reconstruction"]
    attrs=dict(units="hPa",standard_name="air_pressure",positive="down",axis="Z")
    levels=np.array([1000.,900.,800.])
    col=xr.DataArray(levels,dims="pressure",attrs=attrs)
    src=raw.assign_coords(pressure=col)
    src[VAR]=(("time","pressure","lat","lon"),raw[VAR].values[:,None]+(900.-levels[None,:,None,None])*.020,
              dict(raw[VAR].attrs))
    def peer(ds,ident,inc):
        g=bounded(ds.copy(deep=True).assign_attrs(source_id=ident))
        g=g.assign_coords(pressure=xr.DataArray(900.,attrs=attrs))
        g[VAR].values[:]+=inc
        return g
    p=peer(c.sources[1].dataset,"independent bounded model contributor at native 900 hPa",.22)
    f=peer(r.fine,"independent bounded sparse model at same 900 hPa",.42)
    cp=peer(r.coarse,"earlier independent measured area instrument at same 900 hPa",.82)
    c=replace(c,sources=(EcoDataBundle(src),EcoDataBundle(p)),
        parameters={**c.parameters,"reconstruction":Reconstruction(f,cp,r.request)})
    a=("level","vertical.metpy",["source:0"],dict(vertical_coordinate="pressure",target_levels=[900.]))
    b=(A[0],A[1],[a[0],"source:1"],A[3])
    out=run(c,graph(a,b))
    z=out.data.dataset
    assert backend_report(out,b[1])["vertical_interpolation"] is False and z.pressure.item()==900.
    assert z.pressure.ndim==0 and z.pressure.attrs["units"]=="hPa"
    np.testing.assert_array_equal(z.time,t)
    np.testing.assert_allclose(c.parameters["reconstruction"].aggregate(z[VAR]),
                               c.parameters["reconstruction"].coarse_values,rtol=0,atol=1e-9)
    edit=src.copy(deep=True);edit[VAR].values[2,1,2,2]+=.87
    changed=run(replace(c,sources=(EcoDataBundle(edit),c.sources[1])),graph(a,b)).data.dataset
    delta=float(abs(changed[VAR]-z[VAR]).max())
    assert delta>.49
    np.testing.assert_array_equal((changed[VAR]-z[VAR]).values[[0,1,3,4,5]],0.)
    for bad in ([875.],[900.,800.]):
        with pytest.raises(ValueError,match="original exactly selected"):
            run(c,graph((a[0],a[1],a[2],dict(vertical_coordinate="pressure",target_levels=bad)),b))
    p=p.assign_coords(pressure=xr.DataArray(925.,attrs=attrs))
    with pytest.raises(ValueError,match="same area, pressure"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(p))),graph(a,b))
    netcdf(z,VAR)
    log(case=33,actual_pressure_hPa=900,A_only_K=delta,NC=True)
