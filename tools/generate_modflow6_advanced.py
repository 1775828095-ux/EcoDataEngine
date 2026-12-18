"""Synthetic groundwater exercise. No field observations or fitted parameters."""
from pathlib import Path
import numpy as np
import xarray as xr


def example(mesh=False, solute=True, heat=True, lake=True, *, ny=5, nx=8, background=0.):
    yy,xx = np.indices((ny,nx))
    coords = dict(period=np.arange(3),layer=np.arange(2))
    if lake:
        coords["lake"] = [0]
    meta = dict(modflow_schema="ecodata.mf6.v2",crs="EPSG:32618",
                vertical_datum="synthetic datum",source_id="synthetic-primary",
                provenance="synthetic_benchmark")
    if mesh:
        coords.update(cell=np.arange(nx*ny),vertex=np.arange((nx+1)*(ny+1)))
        flat = ("cell",)
    else:
        coords.update(x=("x",500050.+100*np.arange(nx),{"units":"m"}),
                      y=("y",4100450.-100*np.arange(ny),{"units":"m"}))
        meta.update(delr=100.,delc=100.)
        flat = ("y","x")
    ds = xr.Dataset(coords=coords,attrs=meta)
    def add(name,dims,unit,v):
        shape = tuple(ds.sizes[d] for d in dims)
        ds[name] = dims,np.broadcast_to(v,shape).astype(float),{"units":unit}

    if mesh:
        y,x = np.indices((ny+1,nx+1))
        warp = np.sin(np.pi*x/nx)*np.sin(np.pi*y/ny)
        add("vertex_x",("vertex",),"m",500000.+(100*x+12*warp).ravel())
        add("vertex_y",("vertex",),"m",4100500.-(100*y+8*warp).ravel())
        tl = (yy*(nx+1)+xx).ravel()
        ds["cell_vertices"] = ("cell","corner"),np.stack((tl,tl+1,tl+nx+2,tl+nx+1),axis=1)
        xx,yy = xx.ravel(),yy.ravel()
    full = ("layer",*flat)
    series = ("period",*full)
    surface = ("period",*flat)
    layer = np.arange(2).reshape((2,)+(1,)*len(flat))
    def periods(*args):
        return np.array(args).reshape((3,)+(1,)*len(full))
    add("period_length",("period",),"d",[1,4,6])
    add("nstp",("period",),"1",[1,2,3])
    add("transient",("period",),"1",[0,1,1])
    add("top",flat,"m",10.)
    add("bottom",full,"m",5.-layer*5)
    add("initial_head",full,"m",12.-xx/(nx-1))
    add("hydraulic_conductivity",full,"m/day",6.-layer*2+np.sin(xx)+.2*yy)
    add("vertical_conductivity",full,"m/day",.5-layer*.1)
    add("convertible",full,"1",0.)
    add("specific_storage",full,"1/m",.0002)
    lake_cell = ((xx==3)&(yy==1)) if lake else np.zeros_like(xx,bool)
    add("recharge",surface,"m/day",np.where(lake_cell,0.,periods(.0001,.0002,.00015)[:,0]))
    add("constant_head",series,"m",np.where(xx==0,12.,np.where(xx==nx-1,11.,np.nan)))
    add("well_rate",series,"m3/day",np.where((layer==1)&(xx==5)&(yy==3),periods(-1.,-8.,-4.),np.nan))
    river = (layer==0)&(xx==6)&(yy==2)
    add("river_stage",series,"m",np.where(river,periods(11.4,11.6,11.3),np.nan))
    add("river_bottom",series,"m",np.where(river,9.,np.nan))
    add("river_conductance",series,"m2/day",np.where(river,3.,np.nan))
    if lake:
        add("lake_id",flat,"1",np.where(lake_cell,0,-1))
        add("lake_leakance",flat,"1/day",np.where(lake_cell,.005,np.nan))
        add("lake_stage",("period","lake"),"m",[[11.8],[11.9],[11.6]])
    if heat or solute:
        add("porosity",full,"1",.25)
    if solute:
        add("initial_concentration",full,"kg/m3",background)
        add("diffusion",full,"m2/day",.0001)
        add("longitudinal_dispersivity",full,"m",3.)
        add("transverse_dispersivity",full,"m",.3)
    if heat:
        add("initial_temperature",full,"degC",15.)
        add("solid_density",full,"kg/m3",2650.)
        add("solid_heat_capacity",full,"J/kg/K",800.)
        add("solid_thermal_conductivity",full,"W/m/K",2.5)
        add("water_thermal_conductivity",full,"W/m/K",.6)
        if lake:
            add("lakebed_thermal_conductivity",("lake",),"W/m/K",1.5)
            add("lakebed_thickness",("lake",),"m",.8)
    for key,src in (("chd","constant_head"),("wel","well_rate"),("rch","recharge"),
                    ("riv","river_stage"),("lake","lake_stage")):
        if src not in ds:
            continue
        active = np.isfinite(ds[src].values)
        if solute:
            add(key+"_concentration",ds[src].dims,"kg/m3",np.where(active,.01 if key=="chd" else 0.,np.nan))
        if heat:
            add(key+"_temperature",ds[src].dims,"degC",np.where(active,21. if key=="chd" else 17.,np.nan))
    return ds


def fused(path,mesh=False):
    from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
    primary = example(mesh,ny=24,nx=30,background=.0001)
    field = "hydraulic_conductivity"
    geometry = ["top","bottom",field]
    if mesh:
        geometry.extend(["vertex_x","vertex_y","cell_vertices"])
    support = primary[geometry].copy(deep=True).assign_attrs(
        source_id="synthetic-support",modflow_role="support")
    r,c = np.indices((24,30))
    if mesh:
        r,c = r.ravel(),c.ravel()
    mask = (r%4==2)&(c%5==1)
    support[field].values[:] += .005*np.cos(r*c)
    primary[field].values[:,mask] = np.nan
    extra = support.copy(deep=True).assign_attrs(modflow_role="supplement")
    support[field].values[:,r>=12] = np.nan
    extra[field].values[:,r<12] = np.nan
    with ZipFile(path,"w") as archive:
        for name,ds in (("main",primary),("support",support),("extra",extra)):
            archive.writestr(ZipInfo(name+".nc"),bytes(ds.to_netcdf(engine="scipy")),
                             compress_type=ZIP_DEFLATED)


if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]/"examples/modflow6"
    fused(root/"layered-fusion.zip")
    fused(root/"mesh-fusion.zip",mesh=True)
    for mesh in (False,True):
        example(mesh,background=.0001 if mesh else 0.).to_netcdf(
            root/("coupled-disv.nc" if mesh else "coupled-dis.nc"),engine="scipy")
