"""Exact actual S2 development windows, independent physical domains, no clamp."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.galileo_s2_radiometry import COLLECTION, official_s2_band_scale
from ecodata.algorithms.s2_dynamic_sample_clock import BLUE, TOA, TOA_ROLE
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report

DYN="bias.dynamic_regime"
UTC=dict(time_basis="UTC",timezone="UTC")


def case(*,toa):
    y=37.8+np.arange(8)*.0002702;x=-123.33+np.arange(8)*.0003405
    ii,jj=np.indices((8,8))
    clock=pd.date_range("2025-09-12T17:12",periods=5,freq="h")
    phase=np.arange(5)[:,None,None]
    physical=TOA if toa else BLUE
    # These are separately defined physical situations. The L1C original
    # model is a native TOA-equivalent simulation; the surface case has its
    # own native BOA coefficients and no TOA metadata at all.
    levels=(.16+.004*ii+.006*jj+.00088*ii*jj+.004*phase
            if toa else .09+.006*ii+.0031*jj+.0011*ii*jj+.002*phase)
    qual=dict(physical_variable=physical,units="1",data_kind="continuous",
        spatial_semantics="grid_estimate",temporal_semantics="instantaneous",
        physical_definition="sampled simulation of atmospheric blue TOA" if toa else "native blue ground surface reflectance simulation")
    if toa:
        qual.update(radiometry_collection=COLLECTION,processing_level="L1C",radiometry_representation="toa_reflectance_fraction",
                    toa_dn_scale=.0001,toa_dn_offset=0.)
    ds=xr.Dataset(dict(B2=(("time","lat","lon"),levels,qual)),
                  coords=dict(time=clock,lat=y,lon=x),
                  attrs={**UTC,"crs":"EPSG:4326","source_id":f"original independent model {physical}","source_role":"simulation"})
    ds.time.attrs.update(UTC)
    vy,vx=np.meshgrid(np.linspace(.25,6.75,6),np.linspace(.17,6.83,6),indexing="ij")
    j=vy.ravel();k=vx.ravel()
    if toa:
        samples=.162+.0045*j+.0058*k+.00078*j*k+.0036*np.arange(5)[:,None]+.0014*np.sin(.29*j-.98*k)
    else:
        samples=.11+.005*j+.0038*k+.00117*j*k+.0016*np.arange(5)[:,None]
    measurements=(np.round(samples/.0001)*.0001).mean(0)
    ob=pd.DataFrame(dict(latitude=y[0]+j*(y[1]-y[0]),longitude=x[0]+k*(x[1]-x[0]),value=measurements,
        time=clock[2],period_start=clock[0],period_end=clock[-1],unit="1",station_id=[f"separate-{q}" for q in range(len(j))],
        contributing_sample_count=len(clock),qc_flag="VALID",variable=physical,split="train",source_role="measured"))
    ob.attrs.update(**UTC,crs="EPSG:4326",source_id=("independent original optical TOA reference" if toa else "independent original ground BOA measurement"),
        source_role="measured",calibration_scope="development_only",temporal_semantics="sample_mean_at_declared_utc_instants",
        sample_times_utc=list(map(str,clock.values)))
    if toa:
        ob.attrs.update({k:qual[k] for k in ("physical_variable","radiometry_collection","processing_level","radiometry_representation","toa_dn_scale","toa_dn_offset")},
                         toa_calibration_measurement_kind=TOA_ROLE,toa_measurement_physical_definition="original controlled calibrated blue top-of-atmosphere reflectometer pixel samples")
    c=AlgorithmContext((EcoDataBundle(ds),),"B2","continuous",observations=ob,model_constraints={"nonnegative":True,"unit":"1"})
    a=graph(("actual_dynamic",DYN,["source:0"],{}))
    return c,ds,ob,clock,a


@pytest.mark.parametrize("toa",[False,True])
def test_native_surface_and_toa_are_separate_while_exact_source_clock_is_checked(toa):
    c,raw,obs,t,graph=case(toa=toa)
    r=run(c,graph);z=r.data.dataset;report=backend_report(r,DYN)
    assert report["verified_same_band_S2_native_sample_UTC"]==list(map(str,t.values))
    assert bool(report.get("verified_S2_harmonized_L1C_TOA_sample_clock"))==toa
    np.testing.assert_array_equal(z.time,raw.time)
    assert np.all((z.B2>=0.)&(z.B2<=1.)) and z.B2.attrs["source_role"]=="model_estimate"
    if toa:
        assert official_s2_band_scale(z.B2,"B2")==("toa_reflectance_fraction",10000.)
        assert report["test_used_for_fitting_or_scoring"] is False and report["physical_optical_clipping_used"] is False
    else:
        with pytest.raises(SchemaError,match="L1C TOA"):
            official_s2_band_scale(z.B2,"B2")
    pert=obs.copy(deep=True);pert.loc[9:14,"value"]+=.026
    assert float(abs(z.B2-run(replace(c,observations=pert),graph).data.dataset.B2).max())>.001
    late=obs.copy(deep=True)
    late.attrs["sample_times_utc"]=list(map(str,t.values+np.timedelta64(1,"D")))
    for key in ("time","period_start","period_end"):late[key]+=pd.Timedelta(days=1)
    np.testing.assert_array_equal(late.value,obs.value)
    with pytest.raises(ValueError,match="same actual model UTC"):
        run(replace(c,observations=late),graph)
    netcdf(z,"B2")


@pytest.mark.parametrize("variant,reason",[
    ("measured_grid","original modeled TOA"),
    ("hidden_holdout","train-only measured"),
    ("modeled_measurement","original measured optical"),
    ("wrong_band","train-only measured"),
    ("missing_source_role","original same-band harmonized TOA"),
    ("same_source","independent train-only"),
    ("inconsistent_level","original same-band"),
    ("numeric_clock","no numeric time offsets"),
    ("outside_footprint","WGS84 footprint"),
    ("fraction_outside","native UTC reflectance"),
    ("inverted","invalid radiometric slope"),
])
def test_l1c_refuses_unqualified_parts_before_any_relabel_or_clipping(variant,reason):
    c,raw,ob,_,graph=case(toa=True)
    changes=raw.copy(deep=True);o=ob.copy(deep=True)
    if variant=="measured_grid": changes.attrs["source_role"]="measured"
    elif variant=="hidden_holdout":o.loc[0,"partition"]="acceptance"
    elif variant=="modeled_measurement":o.loc[0,"source_role"]="model_estimate"
    elif variant=="wrong_band":o.loc[0,"variable"]="sentinel2_green_top_of_atmosphere_reflectance"
    elif variant=="missing_source_role":o.attrs.pop("toa_calibration_measurement_kind")
    elif variant=="same_source":o.attrs["source_id"]=raw.attrs["source_id"]
    elif variant=="inconsistent_level":o.attrs["processing_level"]="L2A"
    elif variant=="numeric_clock":o["period_start"]=o.period_start.astype(object);o.loc[0,"period_start"]=100
    elif variant=="outside_footprint":o.loc[0,"latitude"]=38.
    elif variant=="fraction_outside":changes.B2.values[0,0,0]=1.02
    elif variant=="inverted":o["value"]=1.-o.value
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(EcoDataBundle(changes),),observations=o),graph)
