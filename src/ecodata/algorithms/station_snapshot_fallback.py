"""Independent native modeled snapshot gaps may use a live station interpolation donor."""
import numpy as np

from .modeled_spatial_fallback import _held
from .native_nearest_edk import _identity
from .raster_reconstruction_task import _utc_declared

IDW="fusion.idw"
KRIGE="station.pykrige_universal3d"
METPY=frozenset({"station.metpy_barnes","station.metpy_cressman"})
METHODS={IDW:("lat","lon"),KRIGE:("z","lat","lon"),**{m:("lat","lon") for m in METPY}}
METPY_DONOR="_verified_metpy_snapshot_donor_context"
B="fusion.series_missing_fallback"
ROLE="modeled_fallback_primary"
RECEIPT="verified_actual_station_snapshot_fallback"
MASK="native_station_interpolation_fallback_mask"
MODEL={"forecast","simulation","model","model_estimate"}


def checked(context):
    if len(context.sources)!=2:
        return None
    raw_idx=[i for i,s in enumerate(context.sources) if s.dataset.attrs.get("ecodata_resource_role")==ROLE]
    if len(raw_idx)!=1:
        return None
    raw_idx,=raw_idx
    original,partner=context.sources[raw_idx],context.sources[1-raw_idx]
    raw,derived=original.dataset,partner.dataset
    event=partner.history[-1] if partner.history else None
    if event is None or event.method not in METHODS:
        return None  # The raw file can still be used in ordinary workflows.
    v=context.variable
    a,b=raw[v],derived[v]
    name=event.method
    support="grid_estimate" if name==IDW else "point_estimate"
    if (original.history or not _identity(raw) or not _identity(derived) or _identity(raw)==_identity(derived)
            or raw.attrs.get("ecodata_resource_for")!=derived.attrs.get("source_id")
            or raw.attrs.get("ecodata_resource_variable")!=v or _held(raw,a) or _held(derived,b)
            or not a.attrs.get("physical_definition") or a.attrs["physical_definition"]!=b.attrs.get("physical_definition")
            or any(ds.attrs.get("source_role") not in MODEL or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODEL
                   or f.dims!=METHODS[name] or f.attrs.get("spatial_semantics")!=support
                   or ds.attrs.get("crs")!="EPSG:4326" for ds,f in ((raw,a),(derived,b)))):
        raise ValueError("Snapshot fallback needs distinct independently identified modeled sources of the same physical definition and native shape")
    for ds,f in ((raw,a),(derived,b)):
        if ("time" not in f.coords or f.time.dims or f.time.dtype.kind!="M" or np.isnat(f.time.values)
                or not _utc_declared(ds,f) or f.attrs.get("temporal_semantics")!="instantaneous"
                or any(x in ds for x in ("time_bounds","time_bnds"))
                or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")):
            raise ValueError("Interpolated snapshot fallback needs an actual verified UTC instant, not different or manufactured intervals")
        # A point prediction at a named grid centre is not an areal mean.
        if any(f[k].attrs.get("bounds") or f[k].encoding.get("bounds") for k in ("lat","lon")):
            raise ValueError("Station centre prediction cannot fill original areal footprints")
    if (b.time.values!=a.time.values or event.parameters.get("verified_observation_epoch")!=str(b.time.values)):
        raise ValueError("Independent snapshots must share the same actual measured-supported UTC instant")
    if name==IDW and not event.parameters.get("uncertainty_measured_source_id"):
        raise ValueError("IDW gap donation needs an actual identified measured cohort")
    if name in METPY:
        from hashlib import sha256
        from .gp_observation_interpolation_parent import RECEIPT as FIT

        evidence=event.parameters.get(FIT) or {}
        if (not evidence.get("station_keys") or not evidence.get("source_fingerprint")
                or evidence["source_fingerprint"]==sha256(_identity(raw).encode()).hexdigest()
                or event.parameters.get("test_used_for_fitting") is not False):
            raise ValueError("MetPy fallback needs an independently identified actual same-UTC measured interpolation fit")
    if name==KRIGE:
        d1,d2=(z.z.attrs.get("vertical_datum") for z in (a,b))
        if (not d1 or d1!=d2 or event.parameters.get("verified_metre_vertical_datum")!=d2
                or a.z.attrs.get("units")!="m" or b.z.attrs.get("units")!="m"
                or b.sizes["z"]<2 or not np.array_equal(a.z,b.z)):
            raise ValueError("3D snapshot fallback needs the same real metre levels and vertical datum, never a surface broadcast")
    if name in METPY:
        if (np.isinf(a).any() or np.isinf(b).any() or not np.isfinite(b).any()
                or not bool((np.isfinite(a)|np.isfinite(b)).all()) or MASK in raw):
            raise ValueError("MetPy snapshot fallback must use actual finite estimates at every native gap; incompatible supports cannot be replaced")
    elif not np.isfinite(b).all() or np.isinf(a).any() or MASK in raw:
        raise ValueError("Snapshot donor needs finite live estimates; existing independent fallback lineage cannot be overwritten")
    return dict(**{RECEIPT:name},native_donor_estimates_not_measured=True,
                same_actual_UTC=str(b.time.values),original_independent_model=_identity(raw))


def public_roots(graph):
    """One original geometry plus one explicitly approved native primary."""
    if len(graph["nodes"])!=2:
        return None
    donor,last=graph["nodes"]
    i=last["parameters"].get("primary_index")
    if (donor["algorithm"] not in METHODS or last["algorithm"]!=B or type(i) is not int or i not in (0,1)
            or len(last["parents"])!=2 or last["parents"][1-i]!=donor["id"]
            or len(donor["parents"])!=1 or graph["output"]!=last["id"]):
        return None
    a,q=donor["parents"][0],last["parents"][i]
    if a!=q and a.startswith("source:") and q.startswith("source:"):
        return donor["algorithm"],a,q
    return None


def target_parameters(method,source,raw,v):
    a,b=source[v],raw[v]
    if (raw.attrs.get("ecodata_resource_role")!=ROLE or raw.attrs.get("ecodata_resource_for")!=source.attrs.get("source_id")
            or raw.attrs.get("ecodata_resource_variable")!=v or not _identity(source) or not _identity(raw)
            or _identity(source)==_identity(raw) or source.attrs.get("crs")!="EPSG:4326" or raw.attrs.get("crs")!="EPSG:4326"
            or a.dims!=METHODS[method] or b.dims!=a.dims or a.size>4096 or b.size>4096
            or _held(source,a) or _held(raw,b) or any("time" not in f.coords or f.time.dims or
                f.time.dtype.kind!="M" or np.isnat(f.time.values) or not _utc_declared(ds,f) for ds,f in ((source,a),(raw,b)))
            or a.time.values!=b.time.values):
        raise ValueError("Snapshot fallback needs independent original geometry and actual same-UTC primary coverage")
    axes={}
    for k in ("lat","lon"):
        x,y=a[k].values,b[k].values
        if (a[k].dims!=(k,) or b[k].dims!=(k,) or min(len(x),len(y))<2 or not np.isfinite(x).all()
                or not np.isfinite(y).all() or not np.all(np.diff(x)>0) or not np.all(np.diff(y)>0)
                or y[0]<x[0] or y[-1]>x[-1]):
            raise ValueError("Snapshot fallback cannot infer or extrapolate the original primary's horizontal geometry")
        axes[k]=b[k]
    params={}
    if method==KRIGE:
        z1,z2=a.z,b.z
        datum=z1.attrs.get("vertical_datum")
        if (not datum or z2.attrs.get("vertical_datum")!=datum or z1.attrs.get("units")!="m" or z2.attrs.get("units")!="m"
                or len(z2)<2 or not np.isin(z2.values,z1.values).all()):
            raise ValueError("Snapshot fallback needs the same real metre levels and vertical datum in both independently declared products")
        params.update(target_z=tuple(z2.values),vertical_unit="m")
    import xarray as xr

    params["target_grid"]=xr.Dataset(coords={**axes,"time":b.time},
                    attrs=dict(crs=raw.attrs["crs"],time_basis="UTC",source_id=raw.attrs["source_id"]))
    if method==KRIGE:
        params["target_grid"].attrs["vertical_datum"]=datum
    return tuple(b.lat.values),tuple(b.lon.values),params



def compile_metpy_donor(rows,key):
    node=rows[key]
    return (node["operation"] in METPY and len(node["parents"])==1 and rows[node["parents"][0]]["operation"]=="source"
            and any(n["operation"]==B and len(n["parents"])==2 and key in n["parents"]
                    and any(parent!=key and rows[parent]["operation"]=="source" for parent in n["parents"])
                    for n in rows.values()))
