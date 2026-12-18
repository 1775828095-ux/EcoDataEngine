"""Explicit synthetic comparison inputs for the extended desktop workflow."""
from pathlib import Path

import numpy as np
import xarray as xr

if __package__:
    from .generate_modflow6_advanced import example
else:
    from generate_modflow6_advanced import example


def mixture(mesh=False,ny=5,nx=8):
    ds = example(mesh=mesh,background=.0001,ny=ny,nx=nx)
    for key in list(ds.data_vars):
        if key.endswith("_concentration") or key in ("diffusion","longitudinal_dispersivity","transverse_dispersivity"):
            ds[key+"_2"] = ds[key].copy(deep=True)
            if key.endswith("_concentration"):
                ds[key].attrs["solute_name"] = "Tracer A"
                ds[key+"_2"].attrs["solute_name"] = "Tracer B"
    for name,value,unit in (("bulk_density",1550.,"kg/m3"),("distribution_coefficient_2",.0004,"m3/kg"),
                            ("decay_rate_2",.03,"1/day"),("sorbed_decay_rate_2",.01,"1/day")):
        ds[name] = ds.bottom.dims,np.full(ds.bottom.shape,value),{"units":unit}
    return ds


def refined(ny=5,nx=8):
    """Two upper cells over each wider lower cell."""
    source = mixture(ny=ny,nx=nx)
    size = ny*nx
    coords = dict(period=np.arange(3),node=np.arange(size+size//2),lake=[0],vertex=np.arange((ny+1)*(nx+1)))
    ds = xr.Dataset(coords=coords,attrs={k:v for k,v in source.attrs.items() if k not in ("delr","delc")})
    y,x = np.indices((ny+1,nx+1))
    ds["vertex_x"] = ("vertex",),500000.+100*x.ravel(),{"units":"m"}
    ds["vertex_y"] = ("vertex",),4100500.-100*y.ravel(),{"units":"m"}
    ds["node_layer"] = ("node",),np.repeat([0,1],[size,size//2])
    faces = []
    for w in (1,2):
        for r in range(ny):
            for c in range(0,nx,w):
                n = r*(nx+1)+c
                faces.append([n,n+w,n+w+nx+1,n+nx+1])
    ds["cell_vertices"] = ("node","corner"),np.array(faces)
    for key,a in source.data_vars.items():
        if "x" not in a.dims:
            ds[key] = a
            continue
        dims = tuple(d for d in a.dims if d not in ("layer","x","y"))+("node",)
        upper = a.isel(layer=0) if "layer" in a.dims else a
        up = upper.values.reshape(*upper.shape[:-2],size)
        if "layer" in a.dims:
            lower = a.isel(layer=1,x=[0,2,*range(5,nx,2)])
            down = lower.values.reshape(*lower.shape[:-2],size//2)
        else:
            down = np.full((*up.shape[:-1],size//2),{"top":5.,"lake_id":-1.}.get(key,np.nan))
        ds[key] = dims,np.concatenate([up,down],axis=-1),a.attrs
    return ds


def dynamic_lake(ny=5,nx=8):
    ds = refined(ny,nx)
    ds.transient.values[:] = 1
    for name in ("stage","concentration","concentration_2","temperature"):
        ds["lake_initial_"+name] = ds["lake_"+name].isel(period=0,drop=True).copy(deep=True)
        del ds["lake_"+name]
    for term,values in {"rainfall":[.001,.008,0.],"evaporation":[.0006,.0005,.001],
                        "runoff":[1.,3.,0.],"inflow":[2.,15.,1.],"withdrawal":[0.,0.,10.]}.items():
        unit = "m/day" if term in ("rainfall","evaporation") else "m3/day"
        ds["lake_"+term] = ("period","lake"),np.array(values)[:,None],{"units":unit}
        if term in ("rainfall","runoff","inflow"):
            for key,num in (("concentration",.00015),("concentration_2",.00005),("temperature",17.)):
                ds["lake_"+term+"_"+key] = ("period","lake"),np.full((3,1),num),{
                    "units":"degC" if key=="temperature" else "kg/m3"}
    return ds


def fused(path,active=False):
    from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
    ds = dynamic_lake(24,30) if active else refined(24,30)
    k = "hydraulic_conductivity"
    peer = ds[["top","bottom","node_layer","vertex_x","vertex_y","cell_vertices",k]].copy(deep=True)
    peer.attrs.update(source_id="synthetic-B",modflow_role="support")
    r,c = np.concatenate([np.indices((24,n)).reshape(2,-1) for n in (30,15)],axis=1)
    peer[k].values[:] += .005*np.cos(r*c)
    ds[k].values[(r%4==2)&(c%5==1)] = np.nan
    extra = peer.copy(deep=True).assign_attrs(modflow_role="supplement")
    peer[k].values[r>=12] = np.nan
    extra[k].values[r<12] = np.nan
    with ZipFile(path,"w") as archive:
        for n,v in (("main",ds),("support",peer),("extra",extra)):
            archive.writestr(ZipInfo(n+".nc"),bytes(v.to_netcdf(engine="scipy")),compress_type=ZIP_DEFLATED)


if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]/"examples/modflow6"
    mixture().to_netcdf(root/"two-solutes.nc",engine="scipy")
    refined().to_netcdf(root/"refined-disu.nc",engine="scipy")
    fused(root/"refined-fusion.zip")
    fused(root/"active-fusion.zip",active=True)
    dynamic_lake().to_netcdf(root/"dynamic-lake.nc",engine="scipy")
