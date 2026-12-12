"""Observed coarse dynamics plus sparse fine detail, with an explicit operator.

This is a linear residual/projection baseline, NOT STARFM/ESTARFM. The only
fine information is the supplied sparse series; held-out fine fields never
enter this object. No optical-reflectance assumptions are applied to temperature.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import xarray as xr
from scipy.linalg import cho_factor,cho_solve
from scipy import sparse
from ecodata.algorithms.contracts import AlgorithmSpec,Compatibility,AlgorithmResult
from ecodata.algorithms.raster_reconstruction_task import edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import uses_unverified_centre_support

NATIVE_DETAIL_TARGET = "_detail_native_geometry_for_verified_distinct_sink"
NATIVE_CENTRE_TARGET = "_detail_native_geometry_before_new_centre_estimates"


@dataclass
class Reconstruction:
    fine:xr.Dataset
    coarse:xr.Dataset
    request:dict

    def __post_init__(self):
        self.variable=self.request["variable"]
        lat=np.asarray(self.request["target_lat"]);lon=np.asarray(self.request["target_lon"])
        if self.fine[self.variable].attrs.get("spatial_semantics")!="cell_mean" or self.coarse[self.variable].attrs.get("spatial_semantics")!="cell_mean":
            raise ValueError("Observed coarse operator requires declared cell-mean support")
        if any(uses_unverified_centre_support(x,self.variable) for x in (self.fine,self.coarse)):
            raise ValueError("Observed support needs actual area cell means, not centre-derived estimates")
        ay=overlap_weights(edges(lat),edges(self.coarse.lat),True)
        ax=overlap_weights(edges(lon),edges(self.coarse.lon))
        self.operator=sparse.kron(ay,ax,format="csr")
        gram=(self.operator@self.operator.T).toarray()
        self.factor=cho_factor(gram)
        times=pd.DatetimeIndex(self.request["target_times"])
        self.coarse_values=self.coarse[self.variable].sel(time=times).transpose("time","lat","lon")
        self.fine_proxy=self.fine[self.variable].interp(time=times,lat=lat,lon=lon).transpose("time","lat","lon")
        if not np.isfinite(self.fine_proxy).all() or not np.isfinite(self.coarse_values).all():
            raise ValueError("Visible fine anchors/coarse observations do not cover requested domain/time; no extrapolation")
        self.reference_detail=self.nullspace(self.fine_proxy.values)

    def lift(self,values):
        # Right inverse of the declared area-mean observation operator.
        array=np.asarray(values);shape=array.shape
        flat=array.reshape(-1,self.operator.shape[0])
        return np.asarray(self.operator.T@cho_solve(self.factor,flat.T)).T.reshape(*shape[:-2],len(self.request["target_lat"]),len(self.request["target_lon"]))

    def aggregate(self,values):
        a=np.asarray(values);flat=a.reshape(-1,self.operator.shape[1])
        return np.asarray(self.operator@flat.T).T.reshape(*a.shape[:-2],len(self.coarse.lat),len(self.coarse.lon))

    def nullspace(self,values):return np.asarray(values)-self.lift(self.aggregate(values))

    def project(self,values,coarse):return np.asarray(values)+self.lift(np.asarray(coarse)-self.aggregate(values))

    def metrics(self,dataset):
        a=dataset[self.variable].transpose("time","lat","lon").values
        return dict(coarse_error=float(np.sqrt(np.mean((self.aggregate(a)-self.coarse_values.values)**2))),
            detail_error=float(np.sqrt(np.mean((self.nullspace(a)-self.reference_detail)**2))))

    def baseline(self):
        # Before risks are measured from the visible complementary sources.
        coarse_error=float(np.sqrt(np.mean((self.aggregate(self.fine_proxy.values)-self.coarse_values.values)**2)))
        detail_error=float(np.sqrt(np.mean(self.reference_detail**2)))
        return dict(coarse_error=coarse_error,detail_error=detail_error)


def _declared_target(context, actual):
    target=context.parameters.get("target_grid")
    if (not isinstance(target,xr.Dataset) or target.attrs.get("crs")!="EPSG:4326"
            or str(target.attrs.get("split","")).lower() in {"holdout","test","validation","acceptance"}
            or any(k not in target.coords or target[k].dims!=(k,) for k in ("lat","lon"))):
        raise ValueError("Detail needs distinct approved final geometry on physical WGS84 axes")
    approved={target[k].attrs.get("bounds") or target[k].encoding.get("bounds") for k in ("lat","lon")}
    if set(target.data_vars)-approved or set(target.coords)-{"lat","lon"}:
        raise ValueError("Detail final geometry cannot supply other fields or another clock")
    for k,requested in (("lat",context.target_lat),("lon",context.target_lon)):
        q=target[k].values
        if (requested is None or len(q)<2 or q.dtype.kind not in "fiu" or not np.isfinite(q).all()
                or not np.all(np.diff(q)>0) or not np.array_equal(q,requested)
                or q.min()<actual[k].min() or q.max()>actual[k].max()):
            raise ValueError("Detail final geometry needs the approved axes within the actual native tile")


def _preserve_actual_native_bounds(native,output,variable):
    from .raster_reconstruction_task import grid_edges,_utc_declared
    from .unchanged_time_support import preserve_unchanged_time_support

    for axis in ("lat","lon"):
        key=native[axis].attrs.get("bounds") or native[axis].encoding.get("bounds")
        if (key and key in native and native[key].dims[0]==axis
                and native[key].ndim==2 and native[key].shape==(native.sizes[axis],2)
                and native[axis].equals(output[axis])):
            try:
                grid_edges(native,axis)
            except (ValueError,TypeError):
                pass
            else:
                output[key]=native[key]
                continue
        if key and key not in output:
            output[axis].attrs.pop("bounds",None)
            output[axis].encoding.pop("bounds",None)
    clock=native.time
    label=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    if label and label in native and _utc_declared(native,native[variable]):
        bounds=native[label]
        if (bounds.dtype.kind=="M" and bounds.shape==(len(clock),2)
                and bounds.dims[0]=="time" and not np.isnat(bounds.values).any()):
            a,b=bounds.values.T
            x=clock.values
            if np.all((a<b)&(a<=x)&(x<=b)) and np.all(b[:-1]<=a[1:]):
                return preserve_unchanged_time_support(native,output)
    if label:
        output.time.attrs.pop("bounds",None)
        output.time.encoding.pop("bounds",None)
    return output


def _check_live_resampled_intervals(context):
    from .xclim_monthly_support import _one_month, _one_period_per_selected_month

    indexed = [(i, parent.history[-1]) for i,parent in enumerate(context.sources) if parent.history]
    xclim = [(i, ev) for i,ev in indexed if ev.method=="temporal.xclim_statistics"]
    if not xclim and not any(ev.method=="temporal.semantic_resample"
                           and ev.parameters.get("temporal_semantics")=="mean" for _,ev in indexed):
        return
    from .raster_reconstruction_task import _utc_declared, grid_edges

    contract=context.parameters["reconstruction"]
    field=context.sources[0].dataset[context.variable]
    expected=tuple(field.attrs.get(k) for k in ("physical_variable","units"))
    message="Detail overlap-mean needs exact actual UTC interval endpoints and physical quantities on both parents and source resources"

    def verified(ds):
        f=ds.get(context.variable);t=ds.coords.get("time")
        if (f is None or t is None or set(f.dims)!={"time","lat","lon"} or t.dims!=("time",)
                or t.dtype.kind!="M" or not len(t) or np.isnat(t.values).any()
                or not _utc_declared(ds,f) or f.attrs.get("temporal_semantics") not in {"mean","interval_mean"}
                or not all(expected) or tuple(f.attrs.get(k) for k in ("physical_variable","units"))!=expected):
            raise ValueError(message)
        name=t.attrs.get("bounds") or t.encoding.get("bounds")
        b=ds.get(name) if name else None
        if (b is None or b.ndim!=2 or b.dims[0]!="time" or b.shape!=(len(t),2) or b.dtype.kind!="M"
                or np.isnat(b.values).any()):
            raise ValueError(message)
        times=t.values.astype("datetime64[ns]");edges=b.values.astype("datetime64[ns]")
        low,high=edges.T
        if (not np.all(np.diff(times)>np.timedelta64(0,"ns")) or not np.all((low<high)&(low<=times)&(times<=high))
                or not np.all(high[:-1]<=low[1:])):
            raise ValueError(message)
        return {time:tuple(edge) for time,edge in zip(times,edges)}

    before,other=(verified(b.dataset) for b in context.sources)
    fine,coarse=verified(contract.fine),verified(contract.coarse)
    if (before!=other or any(coarse.get(label)!=value for label,value in before.items())
            or any(fine.get(label)!=value for label,value in before.items() if label in fine)
            or len(set(before).intersection(fine))<2):
        raise ValueError(message)
    if xclim:
        monthly_error="Detail needs complete matching UTC calendar-month area means and original full-cell bounds; never relabel another statistic or shift a month"
        datasets=[parent.dataset for parent in context.sources]
        for i,ev in xclim:
            actual=datasets[i][context.variable]
            if ev.parameters.get("statistic")!="mean" or not _one_month(ev.parameters.get("target_frequency")):
                raise ValueError(monthly_error)
            windows=_one_period_per_selected_month(actual)
            if not np.array_equal(windows,np.array(list(before.values()))):
                raise ValueError(monthly_error)
        for items in (before,fine,coarse):
            labels=pd.DatetimeIndex(list(items))
            month_end=(labels+pd.offsets.MonthBegin(1)).values
            actual=np.asarray(list(items.values()))
            if (not labels.is_month_start.all() or not (labels==labels.normalize()).all()
                    or not np.array_equal(actual,np.column_stack([labels.values,month_end]))):
                raise ValueError(monthly_error)
        for ds in (*datasets,contract.fine,contract.coarse):
            if ds.attrs.get("crs")!="EPSG:4326":
                raise ValueError(monthly_error)
            for axis in ("lat","lon"):
                name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
                if (not name or name not in ds
                        or not np.allclose(grid_edges(ds,axis),edges(ds[axis]),rtol=0,atol=1e-10)):
                    raise ValueError(monthly_error)
        for axis in ("lat","lon"):
            if not np.array_equal(contract.fine[axis], datasets[0][axis]):
                raise ValueError(monthly_error)
    elif len({(end-start,start-label,end-label)
              for items in (before,fine) for label,(start,end) in items.items()})!=1:
        raise ValueError(message)


class SpatiotemporalDetail:
    spec=AlgorithmSpec("fusion.spatiotemporal_detail","Sparse fine detail and observed coarse dynamics","1",
        "multi_source_fusion","available",("fine_low_frequency","coarse_high_frequency"),("continuous",),
        compute="low",capabilities=("multi_source_fusion","temporal_detail_transfer","declared_observation_consistency"),
        input_contract=dict(source_arity=2,requires_resources=["reconstruction"],required_spatial_support="cell_mean",
                            requires_parameters=["fine_index","detail_strength"]),
        output_contract=dict(uncertainty_estimated=False),
        backend="SciPy linear solve and existing area observation/residual kernels; not STARFM")

    def parameter_proposals(self,context,rng):
        r=context.parameters.get('reconstruction')
        if not isinstance(r,Reconstruction) or len(context.sources)!=2:return []
        indices=[i for i,s in enumerate(context.sources) if s.dataset.attrs.get('source_id')==r.fine.attrs.get('source_id')]
        if len(indices)!=1:return []
        # Full observed detail is the unshrunk default; uniform exploration
        # samples the admissible continuous shrinkage domain, without truth.
        return [dict(fine_index=indices[0],detail_strength=float(a)) for a in (1.,rng.uniform(0,1))]

    def compatibility(self,context):
        p=context.parameters
        valid=(len(context.sources)==2 and isinstance(p.get("reconstruction"),Reconstruction) and
            p.get("fine_index") in {0,1} and isinstance(p.get("detail_strength"),(int,float)) and 0<=p["detail_strength"]<=1)
        if not valid:return Compatibility(False,('Explicit visible-source reconstruction contract and two aligned fields required',))
        from .detail_native_pressure import native_pressure_context
        from ecodata.core.exceptions import SchemaError

        try:
            context,_=native_pressure_context(context)
            fields=[s.dataset[context.variable] for s in context.sources]
            if any(set(a.dims)!={"time","lat","lon"} for a in fields):
                raise ValueError('Detail transfer requires time/lat/lon fields on both parent edges')
            if any(a.attrs.get("spatial_semantics")!="cell_mean" for a in fields):
                raise ValueError('Detail transfer requires declared cell-mean support on both parent edges')
            if any(uses_unverified_centre_support(s.dataset,context.variable) for s in context.sources):
                raise ValueError('Detail transfer needs actual area cell means, not centre-derived estimates')
            xr.align(*fields,join='exact')
            _check_live_resampled_intervals(context)
            from .detail_linear_original_time import check as bound_native_linear

            bound_native_linear(context)
            from .detail_nonnegative_native_snapshot import validate_detail

            validate_detail(context)
            from .detail_qp_area import check_qp_input

            check_qp_input(context)
            if any(not np.isfinite(a).all() for a in fields):raise ValueError('Finite parent fields required')
            if p.get(NATIVE_DETAIL_TARGET) is True:
                geometry=p["reconstruction"].request
                _declared_target(context,fields[0])
                if p.get(NATIVE_CENTRE_TARGET) is True:
                    from .native_nearest_edk import _identity, _protected
                    target=p["target_grid"]
                    if (_protected(target.attrs) or not _identity(target)
                            or any(_identity(target)==_identity(src.dataset) for src in context.sources)
                            or all(np.isin(target[k].values,fields[0][k].values).all() for k in ("lat","lon"))):
                        raise ValueError("Detail centre resampling needs a separately identified approved grid with genuinely new centres")
            else:
                geometry=dict(target_lat=context.target_lat,target_lon=context.target_lon)
            if any(not np.array_equal(fields[0][axis],geometry["target_"+axis]) for axis in ("lat","lon")):
                raise ValueError('Reconstruction requires target-grid parents')
            p['reconstruction'].coarse_values.sel(time=fields[0].time)
        except (ValueError,KeyError,SchemaError) as exc:return Compatibility(False,(str(exc),))
        return Compatibility(True,())

    def run(self,context):
        if not self.compatibility(context).eligible:raise ValueError("Invalid spatiotemporal-detail contract")
        from .detail_native_pressure import native_pressure_context

        context,pressure_pa=native_pressure_context(context)
        p=context.parameters;r=p["reconstruction"];index=p["fine_index"]
        fine=context.sources[index].dataset[context.variable].transpose("time","lat","lon")
        coarse=context.sources[1-index].dataset[context.variable].transpose("time","lat","lon")
        xr.align(fine,coarse,join="exact")
        alpha=p["detail_strength"]
        initial=alpha*fine.values+(1-alpha)*coarse.values
        coarse_observed=r.coarse_values.sel(time=fine.time).values
        values=r.project(initial,coarse_observed)
        native=context.sources[index].dataset
        output=native[[context.variable]].copy()
        output[context.variable]=fine.copy(data=values).transpose(*output[context.variable].dims)
        output=_preserve_actual_native_bounds(native,output,context.variable)
        output.attrs.update(data_role="spatiotemporal_reconstruction",uncertainty_estimated=False)
        actual=EcoDataBundle(output)
        evidence={}
        from .detail_qp_area import check_qp_input
        if check_qp_input(context):
            actual.dataset.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            actual.dataset[context.variable].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            evidence["actual_spherical_area_qp_preserved_as_modeled_input"]=True
        from .detail_linear_original_time import DONORS, check as bound_native_linear
        if (donor_source:=bound_native_linear(context)) is not None:
            for name in DONORS:
                actual.dataset[name]=donor_source[name].variable
                actual.dataset[name].attrs["time_basis"]="UTC"
            typed=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                       temporal_estimate_not_observation="true")
            actual.dataset.attrs.update(typed)
            actual.dataset[context.variable].attrs.update(typed)
            evidence["actual_native_area_temporal_donors_retained"]=True
        history=context.sources[index].history
        if (history and history[-1].method in {"baseline.temporal_linear", "baseline.temporal_nearest", "baseline.temporal_ffill"}
                and history[-1].parameters.get("native_hourly_grid") is True):
            # Reconstructed original contributors and new B estimates are not
            # the same uncertainty/missingness mask, even on matching axes.
            from dataclasses import replace
            from .temporal_native_grid import retain_native_recovery_provenance

            actual,evidence=retain_native_recovery_provenance(
                replace(context,sources=(context.sources[index],)),actual)
        report=dict(detail_strength=alpha,coarse_constraint="exact declared cell-mean operator",reference_used=False,
            assumptions="fine nullspace detail interpolated from supplied anchors; not subpixel truth recovery proof",**evidence)
        if pressure_pa is not None:
            report.update(same_actual_native_pressure_Pa=pressure_pa,vertical_interpolation=False)
        from .native_modeled_fallback import _bounds
        from .native_nearest_edk import _identity, _protected
        from ecodata.core.exceptions import SchemaError
        from hashlib import sha256

        source_roles=(*[s.dataset for s in context.sources],r.fine,r.coarse)
        ids=[_identity(ds) for ds in source_roles]
        if (all(ids) and len(set(ids))==4
                and all(not _protected(ds.attrs,ds[context.variable].attrs) for ds in source_roles)):
            report["native_detail_sources_for_selected_quality"]=tuple(sha256(k.encode()).hexdigest() for k in ids)
        try:
            requested=actual.dataset[context.variable]
            intervals=_bounds(actual.dataset,requested)
            origins=(context.sources[0].dataset,context.sources[1].dataset,r.coarse)
            valid=all(
                 _identity(src) and not _protected(src.attrs,src[context.variable].attrs)
                 and all(src[context.variable].attrs.get(k)==requested.attrs.get(k) for k in
                         ("units","physical_variable","temporal_semantics"))
                 and np.array_equal(src.time,requested.time)
                 and np.array_equal(_bounds(src,src[context.variable]),intervals) for src in origins)
            if valid and len({_identity(src) for src in origins})>=2:
                report["verified_original_collocated_utc_detail"]=True
        except (SchemaError,ValueError,KeyError,AttributeError,TypeError):
            pass  # Other Detail uses are not proof of identical native intervals for model fallback.
        from .detail_total_error import recipe as total_error_recipe

        report.update(total_error_recipe(context,actual.dataset,report))
        record=TransformRecord(self.spec.id,report,int(fine.size+coarse.size),int(fine.size))
        return AlgorithmResult(EcoDataBundle(actual.dataset,actual.history+(record,)),self.spec.id,report)
