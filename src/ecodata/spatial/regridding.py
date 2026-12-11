from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError, SemanticError
from ecodata.core.schemas import EcoDataBundle, TransformRecord, TransformResult


TOTAL_REPROJECTION_REASON = (
    "Cell totals require conservative allocation by source/target cell overlap; "
    "nearest and bilinear CRS reprojection cannot preserve per-cell totals."
)


def requires_total_conservation(dataset, variable, semantic_type=None):
    """Identify extensive spatial support without treating temporal sums as spatial totals."""
    import re

    field = dataset[variable]
    # Field declarations override dataset-wide defaults on mixed-variable grids.
    support = field.attrs.get("spatial_semantics", dataset.attrs.get("spatial_semantics"))
    kind = field.attrs.get("data_kind", dataset.attrs.get("data_kind"))
    if support == "cell_total" or kind in {"integer_count", "cell_total"} or semantic_type in {"integer_count", "cell_total"}:
        return True
    methods = str(field.attrs.get("cell_methods", "")).casefold()
    # CF can write either "area: sum" or grouped coordinate axes ("lat: lon: sum").
    for axes in re.findall(r"((?:\b[a-z_]\w*\s*:\s*)+)sum\b", re.sub(r"\([^)]*\)", "", methods)):
        names = {value.strip() for value in axes.split(":") if value.strip()}
        if names & {"area", "lat", "lon", "latitude", "longitude", "x", "y"}:
            return True
    return False


def normalize_grid_axes(dataset: xr.Dataset, axes=("lat", "lon")):
    """Reverse descending axes together with all dependent arrays."""
    reversed_axes = []
    for axis in axes:
        if axis not in dataset.dims:
            continue
        values = np.asarray(dataset[axis].values, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise SchemaError(f"空间坐标 {axis} 必须是一维有限数值")
        differences = np.diff(values)
        if np.all(differences > 0):
            continue
        if np.all(differences < 0):
            dataset = dataset.isel({axis: slice(None, None, -1)})
            reversed_axes.append(axis)
        else:
            raise SchemaError(f"空间坐标 {axis} 存在重复或非单调排列，无法自动翻转")
    return dataset, reversed_axes


@dataclass(frozen=True)
class RegridConfig:
    method: str
    target_lat: tuple[float, ...]
    target_lon: tuple[float, ...]
    variable: str = "value"


class GridRegridder:
    name = "spatial.regrid"

    def __init__(self, config: RegridConfig):
        self.config = config

    def validate_input(self, data: EcoDataBundle) -> None:
        dataset = data.dataset
        if self.config.method not in {"nearest", "bilinear", "conservative"}:
            raise SchemaError(f"Unsupported regridding method: {self.config.method}")
        if self.config.variable not in dataset:
            raise SchemaError(f"Variable '{self.config.variable}' is missing")
        if not {"lat", "lon"}.issubset(dataset[self.config.variable].dims):
            raise SchemaError("Spatial regridding requires rectilinear lat and lon dimensions")
        if len(self.config.target_lat) < 2 or len(self.config.target_lon) < 2:
            raise SchemaError("Target grid requires at least two coordinates per axis")
        if not (_strictly_increasing(dataset["lat"].values) and _strictly_increasing(dataset["lon"].values)):
            raise SchemaError("Source lat/lon coordinates must be strictly increasing")
        if not (_strictly_increasing(self.config.target_lat) and _strictly_increasing(self.config.target_lon)):
            raise SchemaError("Target lat/lon coordinates must be strictly increasing")
        kind = dataset[self.config.variable].attrs.get("data_kind", dataset.attrs.get("data_kind"))
        if self.config.method != "nearest" and kind != "continuous":
            raise SemanticError("Bilinear and conservative regridding require continuous data")
        spatial = dataset[self.config.variable].attrs.get(
            "spatial_semantics", dataset.attrs.get("spatial_semantics")
        )
        if self.config.method == "conservative" and spatial not in {"cell_mean", "flux"}:
            raise SemanticError("Conservative regridding requires cell_mean or flux spatial semantics")

    def apply(self, data: EcoDataBundle) -> TransformResult:
        normalized, reversed_axes = normalize_grid_axes(data.dataset)
        data = EcoDataBundle(normalized, data.history)
        self.validate_input(data)
        started = perf_counter()
        variable = self.config.variable
        selected = data.dataset[[variable]]
        target = xr.Dataset(coords={"lat": np.asarray(self.config.target_lat), "lon": np.asarray(self.config.target_lon)})
        from ecodata.engines.grid import GridEngine
        output, backend = GridEngine().regrid(selected, target, self.config.method)
        output.attrs.update(data.dataset.attrs)
        output.attrs.update(
            {"processing_stage": "spatial_regridded", "spatial_regridding_method": self.config.method}
        )
        output[variable].attrs.update(data.dataset[variable].attrs)
        for axis in ("lat", "lon"):
            output[axis].attrs.update(data.dataset[axis].attrs)
        record = TransformRecord(
            method=f"{self.name}.{self.config.method}",
            parameters={"method": self.config.method, "variable": variable, "reversed_axes": reversed_axes, **backend},
            input_rows=int(data.dataset[variable].size),
            output_rows=int(output[variable].size),
            elapsed_seconds=perf_counter() - started,
        )
        bundle = EcoDataBundle(output, data.history + (record,))
        return TransformResult(bundle, record)


def _strictly_increasing(values) -> bool:
    values = np.asarray(values, dtype=float)
    return values.ndim == 1 and np.isfinite(values).all() and np.all(np.diff(values) > 0)


def remap_grid_window(values, source_affine, source_crs, shape, target_affine, target_crs, method):
    from rasterio.warp import reproject
    if method == "conservative":
        if min(values.shape + shape) < 2:
            return np.full(shape,np.nan)

        def coords(affine, size):
            return dict(lat=affine.f+(np.arange(size[0])+.5)*affine.e,
                        lon=affine.c+(np.arange(size[1])+.5)*affine.a)

        target=coords(target_affine,shape)
        ds=xr.Dataset({'value':(('lat','lon'),values,dict(data_kind='continuous',spatial_semantics='cell_mean'))},
                      coords=coords(source_affine,values.shape),attrs=dict(crs=str(source_crs)))
        kernel=GridRegridder(RegridConfig('conservative',tuple(sorted(target['lat'])),tuple(sorted(target['lon']))))
        out=kernel.apply(EcoDataBundle(ds)).data.dataset.value
        if not np.isfinite(values).all():
            valid=xr.where(ds.value.notnull(),1.,0.).assign_attrs(ds.value.attrs)
            coverage=kernel.apply(EcoDataBundle(ds.assign(value=valid))).data.dataset.value
            out=out.where(coverage>=1.-1e-8)
        return out.sel(**target).values
    output=np.full(shape,np.nan)
    reproject(values,output,src_transform=source_affine,src_crs=source_crs,src_nodata=np.nan,
              dst_transform=target_affine,dst_crs=target_crs,dst_nodata=np.nan,resampling=method)
    return output


def reconstruction_grid_input(values, affine, crs, method):
    """Use the same degradation and prepared input grid at preflight and full search."""
    from affine import Affine
    from rasterio.warp import Resampling
    if affine.e>0:
        north_up=affine@Affine.translation(0,values.shape[0])@Affine.scale(1,-1)
        return reconstruction_grid_input(values[::-1],north_up,crs,method)[::-1]
    size=tuple((n+1)//2 for n in values.shape)
    coarse=affine@Affine.scale(values.shape[1]/size[1],values.shape[0]/size[0])
    downsample="conservative" if method=="conservative" else Resampling.average
    reduced=remap_grid_window(values,affine,crs,size,coarse,crs,downsample)
    return remap_grid_window(reduced,coarse,crs,values.shape,affine,crs,method)


def window_alignment_methods():
    from rasterio.warp import Resampling
    return {"raster_task.spatial.nearest":Resampling.nearest, "raster_task.spatial.bilinear":Resampling.bilinear,
            "spatial.regrid.conservative":"conservative"}


def target_grid_spec(value):
    """Explicit user grid requirement; never an algorithm preference."""
    if not isinstance(value,dict) or set(value)!={'crs','latitude_step','longitude_step','extent'}:
        raise ValueError('目标网格需crs、latitude_step、longitude_step、extent')
    from pyproj import CRS
    if not CRS.from_user_input(value['crs']).equals(CRS.from_epsg(4326)) or value['extent']!='intersection':
        raise ValueError('此入口的目标网格目前支持EPSG:4326及共同覆盖intersection')
    for key in ('latitude_step','longitude_step'):
        if isinstance(value[key],bool) or not isinstance(value[key],(int,float)) or not np.isfinite(value[key]) or value[key]<=0:
            raise ValueError('目标网格间距必须是正数，单位为度')
    return dict(value)


def resolve_target_grid(datasets,spec):
    """Common supported center domain; uses geometry only, never field values."""
    spec=target_grid_spec(spec);coords={}
    for axis,key in (('lat','latitude_step'),('lon','longitude_step')):
        # Keep complete target cells inside the common observed center domain.
        # The lightweight backend does not guarantee outer-half-cell support.
        low=max(float(normalize_grid_axes(ds)[0][axis][0]) for ds in datasets)
        high=min(float(normalize_grid_axes(ds)[0][axis][-1]) for ds in datasets);step=spec[key]
        count=int(np.floor((high-low)/step+1e-9))
        if count<2:raise ValueError('目标网格在共同覆盖内不足两个像元：'+axis)
        coords[axis]=low+step*(np.arange(count)+.5)
    return xr.Dataset(coords=coords,attrs=dict(crs='EPSG:4326',grid_origin='common_center_domain_lower_edge'))


def require_target_grid(dataset,target,variable):
    from pyproj import CRS
    if not CRS.from_user_input(dataset.attrs.get('crs','')).equals(CRS.from_epsg(4326)):
        raise ValueError('候选输出坐标基准不符合目标网格')
    for axis in ('lat','lon'):
        if axis not in dataset.coords or not np.array_equal(dataset[axis].values,target[axis].values):
            raise ValueError('候选输出不符合目标网格硬约束：'+axis)
    if dataset[variable].dims!=('time','lat','lon'):
        raise ValueError('候选输出维度不符合目标网格硬约束')
    return dict(status='PASS',shape=list(dataset[variable].shape),
        latitude_step=float(target.lat[1]-target.lat[0]),longitude_step=float(target.lon[1]-target.lon[0]))


def contained_cell_grid(source,target):
    """Keep whole rectilinear reference cells inside the target cell-edge footprint.

    A center inside the domain is insufficient: the entire observation support
    must be covered. Geometry only; never inspect values when selecting cells.
    """
    from ecodata.algorithms.raster_reconstruction_task import edges
    out=source
    for axis in ('lat','lon'):
        bounds=edges(out[axis]);limit=edges(target[axis])
        keep=(bounds[:-1]>=limit[0]-1e-9)&(bounds[1:]<=limit[-1]+1e-9)
        out=out.isel({axis:np.flatnonzero(keep)})
        if out.sizes[axis]<2:
            raise ValueError('Target grid cannot fully cover enough original reference cells: '+axis)
    return out


def reproject_dataset_to_4326(dataset: xr.Dataset, variable: str, method: str = "bilinear") -> xr.Dataset:
    """Reproject a rectilinear projected/non-4326 grid dataset to ascending EPSG:4326 lat/lon."""
    from pyproj import CRS
    raw_crs = dataset.attrs.get("crs")
    if not raw_crs:
        raise SchemaError("空间重投影需要明确声明的 CRS")
    src_crs = CRS.from_user_input(raw_crs)
    if src_crs.equals(CRS.from_epsg(4326)) and {"lat", "lon"} <= set(dataset.dims):
        return normalize_grid_axes(dataset)[0]
    from ecodata.algorithms.bridges import CRSReprojectBridge
    from ecodata.algorithms.contracts import AlgorithmContext

    norm_axes = ("lat", "lon") if {"lat", "lon"} <= set(dataset.dims) else ("y", "x")
    ds_norm, _ = normalize_grid_axes(dataset, axes=norm_axes)
    kind = ds_norm[variable].attrs.get("data_kind", ds_norm.attrs.get("data_kind", "continuous"))
    sem_type = "categorical" if kind == "categorical" else "continuous"
    resampling = "nearest" if (method == "nearest" or sem_type == "categorical") else "bilinear"
    ctx = AlgorithmContext(
        sources=(EcoDataBundle(ds_norm),),
        variable=variable,
        semantic_type=sem_type,
        parameters={"target_crs": "EPSG:4326", "resampling": resampling},
    )
    out = CRSReprojectBridge().run(ctx).data.dataset
    out, _ = normalize_grid_axes(out)
    out.attrs["crs_reprojected_from"] = src_crs.to_string()
    return out


def common_multi_grid(datasets, variable, conservative):
    """Find common coarsest regular lat/lon grid inside the shared extent of N >= 2 grids."""
    grids = [normalize_grid_axes(ds)[0] for ds in datasets]
    axes = ("lat", "lon")
    if not all(set(axes) <= set(ds[variable].dims) and
               all(ds[a].dims == (a,) and ds[a].size >= 2 for a in axes) for ds in grids):
        raise ValueError("该重采样需要原版支持的规则经纬网格")
    differences = [[np.diff(ds[a].values) for a in axes] for ds in grids]
    if not all(np.allclose(step, step[0]) for pair in differences for step in pair):
        raise ValueError("目标分辨率需要规则网格间距")
    steps = [[step[0] for step in pair] for pair in differences]
    target = next(
        (i for i in range(len(grids))
         if all(np.all(np.asarray(steps[i]) >= np.asarray(steps[j]) - 1e-10) for j in range(len(grids)) if j != i)),
        None,
    )
    if target is None:
        raise ValueError("多个坐标轴粗细交叉，须指定目标网格")
    base = grids[target]
    for idx, source in enumerate(grids):
        if idx == target:
            continue
        for j, axis in enumerate(axes):
            half = steps[target][j] / 2 if conservative else 0
            margin = steps[idx][j] / 2 if conservative else 0
            keep = ((base[axis] - half >= float(source[axis][0]) - margin - 1e-9) &
                    (base[axis] + half <= float(source[axis][-1]) + margin + 1e-9))
            base = base.isel({axis: np.flatnonzero(keep.values)})
            if base[axis].size < 2:
                raise ValueError("共同网格覆盖不足两行两列")
    return base, grids, target


def common_pair_grid(datasets, variable, conservative):
    base, grids, target = common_multi_grid(datasets, variable, conservative)
    return base, grids[1 - target], target

