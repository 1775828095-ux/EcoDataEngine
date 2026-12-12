"""The actual live weather RF surface may be sampled as a modeled estimate, not a measurement."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T,RFA
from test_batch024_prior_exact_spatial import backend_report


def points():
    c,d,o,cov,_=rf()
    iy=np.linspace(d.lat.values[0]+.021,d.lat.values[-1]-.036,4)
    ix=np.linspace(d.lon.values[0]+.029,d.lon.values[-1]-.023,4)[::-1]
    geom=xr.Dataset(coords=dict(point=np.arange(4),lat=('point',iy),lon=('point',ix)),
        attrs=dict(crs='EPSG:4326',source_id='independent-specified-point-geometry',ecodata_resource_provenance='geometry_only'))
    return replace(c,sources=(EcoDataBundle(d),EcoDataBundle(geom))),d,o,geom


def sampled(parent=RFA[0], *, method='linear'):
    return ('sample','bridge.grid_to_points',[parent,'source:1'],dict(method=method))


def test_actual_A_only_value_donor_affects_true_sample_preserving_verified_epoch_and_role():
    c,raw,fit,geom=points()
    a=run(c,graph(RFA)).data.dataset
    export=run(c,graph(RFA,sampled()))
    out=export.data.dataset
    np.testing.assert_allclose(out[V],a[V].interp(lat=geom.lat,lon=geom.lon),rtol=0,atol=1e-11)
    assert out.time.values==T and out[V].dims==('point',)
    assert out[V].attrs['spatial_semantics']==out.attrs['spatial_semantics']=='point_estimate'
    assert out[V].attrs['source_role']==out.attrs['source_role']=='model_estimate'
    proof=backend_report(export,'bridge.grid_to_points')
    assert proof['sampled_live_weather_rf'] and proof['physical_measurements'] is False
    changed=fit.copy(deep=True);changed.loc[6:10,'value']+=.83
    c2=replace(c,observations=changed)
    new=run(c2,graph(RFA,sampled())).data.dataset
    assert abs(new[V]-out[V]).max().item()>.05
    bypass=graph(sampled('source:0'))
    xr.testing.assert_identical(run(c2,bypass).data.dataset,run(c,bypass).data.dataset)
    with xr.open_dataset(BytesIO(artifact(out,'actual-same-utc-weather-estimates-at-points.nc',V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],out[V])
        assert nc.time.values==T and nc[V].attrs['spatial_semantics']=='point_estimate'


@pytest.mark.parametrize("kind,evidence",[("held","Protected measurements"),("off-clock","actual modeled UTC"),
                                            ("out-window","no extrapolation"),("not-independent","independent fit inputs")])
def test_refuses_invalid_actual_point_support_or_unattested_prediction(kind,evidence):
    c,raw,o,geom=points()
    if kind=="held":
        geom=geom.assign_attrs(split='holdout')
    elif kind=="off-clock":
        geom=geom.assign_coords(time=T+np.timedelta64(1,'h'))
    elif kind=="out-window":
        geom=geom.assign_coords(lat=('point',np.repeat(float(raw.lat.min())-.1,4)))
    elif kind=="not-independent":
        cov=c.auxiliaries[0].assign_attrs(source_id=raw.attrs['source_id'])
        c=replace(c,auxiliaries=(cov,))
    c=replace(c,sources=(c.sources[0],EcoDataBundle(geom)))
    with pytest.raises(ValueError,match=evidence):
        run(c,graph(RFA,sampled()))
