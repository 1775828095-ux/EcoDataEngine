"""No re-use of QA fit or weighting labels in the actual following affine fit."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run

QA="fusion.quality_aware"
AFF="bias.station_affine"
V="pm25"
P="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
U="ug m-3"
T=pd.Timestamp("2025-08-12T19:13:00")


def setup():
    lat,lon=30.+np.arange(6)*.08,110.+np.arange(6)*.08
    yy,xx=np.indices((6,6))
    truth=10.+.46*yy+.31*xx+.071*xx*yy
    def grid(data,id_):
        return xr.Dataset({V:(("lat","lon"),data,dict(units=U,physical_variable=P,temporal_semantics="instantaneous",
               spatial_semantics="grid_estimate",data_kind="continuous"))}, coords=dict(lat=lat,lon=lon,time=T),
               attrs=dict(crs="EPSG:4326",source_id=id_,source_role="simulation",time_basis="UTC"))
    a=grid(truth+.6+.17*np.sin(yy*.74+xx*.31),"true-independent-model-A")
    b=grid(truth*1.05-.3+.25*np.sin(yy*.24-xx*.66),"true-independent-model-B")
    native=xr.DataArray(truth,dims=("lat","lon"),coords=dict(lat=lat,lon=lon))
    def cohort(name,y,x):
        n=len(x)
        truth=native.interp(lat=xr.DataArray(y,dims="station"),lon=xr.DataArray(x,dims="station")).values
        d=pd.DataFrame(dict(station_id=[f"{name}-{i}" for i in range(n)],latitude=y,longitude=x,
            value=truth+.16*np.sin(np.arange(n)*.57),time=T,variable=P,unit=U,source_role="measured",
            split="train",qc_flag="VALID"))
        d.attrs.update(source_id=name,source_role="measured",crs="EPSG:4326",time_basis="UTC",
                       temporal_semantics="instantaneous")
        return d
    q=cohort("original-quality-fit-and-development-weight",np.linspace(30.053,30.383,12),
             110.+np.roll(np.linspace(.045,.373,12),4))
    q.loc[7:,"split"]="validation"
    q.attrs["quality_validation_scope"]="development_only"
    r=cohort("separate-original-affine-stations",np.linspace(30.031,30.381,6),
             110.+np.roll(np.linspace(.031,.378,6),3))
    ctx=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(b)),V,"continuous",observations=q,
        parameters=dict(require_verified_quality_observations=True,observation_crs="EPSG:4326",calibration_observations=r),
        model_constraints=dict(unit=U))
    return ctx,a,q,r


def test_actual_QA_affine_true_values_and_independent_same_UTC(tmp_path):
    c,m,q,o=setup()
    a=("qa",QA,["source:0","source:1"],{})
    b=("cal",AFF,["qa"],{})
    spec=graph(a,b)
    out=run(c,spec).data.dataset
    assert "fusion_uncertainty" not in out
    alter=m.copy(deep=True);alter[V].values[-2:,-2:]+=.91
    n=run(replace(c,sources=(EcoDataBundle(alter),c.sources[1])),spec).data.dataset
    more=o.copy(deep=True);more.loc[0,"value"]+=.57
    def with_cohort(cohort):
        return replace(c,parameters={**c.parameters,"calibration_observations":cohort})
    w=run(with_cohort(more),spec).data.dataset
    assert float(abs(n[V]-out[V]).max())>.06 and float(abs(w[V]-out[V]).max())>.06
    with xr.open_dataset(BytesIO(artifact(out,"actual-disjoint-utc-cohorts.nc",V)[0][1])) as saved:
        np.testing.assert_array_equal(saved[V],out[V])
        np.testing.assert_array_equal(saved.time,T.to_datetime64())
    same=q[q.split=="train"].copy(deep=True);same.attrs.update(q.attrs)
    renamed=same.copy(deep=True);renamed.attrs["source_id"]="aliased-QA-rows-from-a-new-file"
    renamed["station_id"]=[f"relabeled-{i}" for i in range(len(renamed))]
    for invalid,reason in [(same,"separately named independent"),(renamed,"coordinates overlap"),
          (o.assign(time=o.time+pd.Timedelta(minutes=12)),"times differ"),(o.assign(split="final_test"),"split=train")]:
        with pytest.raises(ValueError,match=reason):run(with_cohort(invalid),spec)
