"""CF categories cannot be interchanged across source codebooks or wrong cells."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch033_live_linear_gp import run

T=np.datetime64("2025-10-01T15:00","ns")
V="cover"
A=dict(id="fill",algorithm="fusion.series_missing_fallback",parents=["source:0","source:1"],parameters={"primary_index":0})
B=dict(id="frac",algorithm="spatial.xarray_fractions",parents=["fill"],parameters={})

def data():
    e=30+np.arange(9)*.03;k=110+np.arange(9)*.03
    y=(e[:-1]+e[1:])/2;x=(k[:-1]+k[1:])/2
    iy,ix=np.indices((8,8)); values=np.where(iy+ix<5,1.,np.where(iy>ix+1,4.,8.))
    p=xr.Dataset({V:(("lat","lon"),values,dict(units="1",spatial_semantics="cell_category",temporal_semantics="instantaneous",
              data_kind="categorical",physical_variable="land_cover_category",
              flag_values=np.array([1,4,8],dtype="i2"),flag_meanings="water grass trees")),
         "lat_bounds":(("lat","bnds"),np.column_stack([e[:-1],e[1:]])),
         "lon_bounds":(("lon","bnds"),np.column_stack([k[:-1],k[1:]]))},
         coords=dict(lat=y,lon=x,time=T),
         attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent field classification A",source_role="model_estimate"))
    for axis in ("lat","lon"):p[axis].attrs["bounds"]=axis+"_bounds"
    p.time.attrs["timezone"]="UTC"
    donor=p.copy(deep=True).assign_attrs(source_id="independent field classification B")
    p[V].values[4,6]=np.nan
    c=AlgorithmContext((EcoDataBundle(p),EcoDataBundle(donor)),V,"categorical",
        tuple((e[::2][1:]+e[::2][:-1])/2),tuple((k[::2][1:]+k[::2][:-1])/2),
        parameters={"spatial_semantics":"cell_category"},model_constraints={"unit":"1"})
    return c,p,donor

def test_readback_keeps_exact_categorical_coverage_closure():
    c,p,donor=data();a=run(c,A)
    np.testing.assert_array_equal(a[V].values[np.isfinite(p[V])],p[V].values[np.isfinite(p[V])])
    o=run(c,A,B)
    np.testing.assert_allclose(o[V].sum("category"),1.,atol=1e-10)
    b=donor.copy(deep=True);b[V].values[4,6]=4.
    perturbed=run(replace(c,sources=(c.sources[0],EcoDataBundle(b))),A,B)
    assert float(abs(perturbed[V]-o[V]).max())>.2
    file,_=artifact(o,"true-landcover-class-fractions.nc",V)
    with xr.open_dataset(BytesIO(file[1])) as read:
        np.testing.assert_array_equal(read[V],o[V])
        np.testing.assert_array_equal(read.category,[1,4,8])
        assert read.time.values==T

@pytest.mark.parametrize("kind,reason",[
    ("legend","code values and meanings"),("float","real integer values"),("pretend","not continuous fields"),
    ("wrong-time","same actual scalar time"),("same-id","same source identity"),("outside","identical actual cell footprints"),
    ("both-missing","missing in both sources"),("holdout","protected scoring data"),
])
def test_actual_category_matches_only(kind,reason):
    c,raw,z=data()
    if kind=="legend":z[V].attrs["flag_meanings"]="trees grass water"
    elif kind=="float":z[V].values[4,6]=4.3
    elif kind=="pretend":z[V].attrs["data_kind"]="continuous"
    elif kind=="wrong-time":z=z.assign_coords(time=T+np.timedelta64(1,"h"))
    elif kind=="same-id":z.attrs["source_id"]=raw.attrs["source_id"]
    elif kind=="outside":
        z.lat_bounds.values[3,1]+=.002
        z.lat_bounds.values[4,0]+=.002
    elif kind=="both-missing":z[V].values[4,6]=np.nan
    elif kind=="holdout":z.attrs["split"]="holdout"
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(z))),A,B)
