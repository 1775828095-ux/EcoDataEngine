"""A real fallback needs post-fallback uncertainty and a separate weighted peer."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

V = "rain"
T = np.datetime64("2024-03-15", "ns") + np.arange(6) * np.timedelta64(1, "D")
FALLBACK = "fusion.series_missing_fallback"
WEIGHTED = "fusion.uncertainty_weighted"
FB = dict(id="fill", algorithm=FALLBACK, parents=["source:0", "source:1"], parameters={"primary_index": 0})
WT = dict(id="weight", algorithm=WEIGHTED, parents=["fill", "source:2"], parameters={})


def source(v, name, shift=0.):
    d = xr.Dataset({V: (("time", "lat", "lon"), np.array(v)[:,None,None], dict(
         units="mm/day", physical_variable="precipitation_amount", spatial_semantics="point",
         temporal_semantics="accumulation", time_basis="UTC")),
         "uncertainty": (("time","lat","lon"), (.27 + shift + .031*np.arange(len(T)))[:,None,None],
             dict(units="mm/day", uncertainty_kind="standard_deviation")),
         "time_bounds": (("time","bounds"), np.column_stack((T,T+np.timedelta64(1,"D"))))},
         coords=dict(time=T, lat=[32.2], lon=[110.3]),
         attrs=dict(source_id=name, station_id="station-112", crs="EPSG:4326", time_basis="UTC"))
    d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    return d


def params(*d,cal=None):
    return AlgorithmContext(tuple(EcoDataBundle(x) for x in d),V,"continuous",
        parameters={"workflow_uncertainty_candidates": (cal,) if cal is not None else ()})


@pytest.fixture
def sample():
    a = source([1.,2.,np.nan,4.,5.,np.nan],"main")
    d = source([.9,2.1,3.1,4.1,4.9,6.1],"donor",.1)
    p = source([1.1,2.4,2.9,4.2,4.8,6.24],"independent-peer",.15)
    mid, _ = execute_field_graph(dict(nodes=[FB],output="fill"),platform_registry(),params(a,d))
    s = mid.drop_vars("uncertainty").rename({V:"uncertainty"}).copy(deep=True)
    s.uncertainty.values[:,0,0] = [.3,.32,.18,.34,.36,.19]
    s.uncertainty.attrs["uncertainty_kind"] = "standard_deviation"
    s.attrs.update(source_id="separate pre-application fallback calibration",
        ecodata_resource_role="output_uncertainty", ecodata_resource_for="main", ecodata_resource_variable=V,
        uncertainty_for_algorithm=FALLBACK, ecodata_resource_provenance="independent_calibration",
        calibration_end="2022-12-31")
    return a,d,p,mid,s


def go(a,d,p,s=None):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(params(a,d,p,cal=s),
        dict(nodes=[FB,WT],output="weight"),auto_bridge=False)


def test_real_fallback_weighted_route_uses_changed_donor_in_netcdf(sample):
    a,d,p,mid,s=sample
    assert np.isnan(mid.uncertainty.values.ravel()[[2,5]]).all()
    idx=[0,1,3,4]
    np.testing.assert_array_equal(mid.uncertainty.values.ravel()[idx],a.uncertainty.values.ravel()[idx])
    first=go(a,d,p,s)
    precision=(s.uncertainty.values.ravel()**-2+p.uncertainty.values.ravel()**-2)
    weight=s.uncertainty.values.ravel()**-2/precision
    expected=weight*mid[V].values.ravel()+(1-weight)*p[V].values.ravel()
    (_,blob),_=artifact(first.data.dataset,"verified-fallback.nc",V)
    with xr.open_dataset(BytesIO(blob)) as opened:
        assert opened[V].dims==("time",) and opened.attrs["station_id"]=="station-112"
        np.testing.assert_allclose(opened[V],expected)
        np.testing.assert_allclose(opened.uncertainty,precision**-.5)
        np.testing.assert_array_equal(opened.time_bounds,a.time_bounds)
    changed=d.copy(deep=True); changed[V].values[2,0,0]+=.81
    alter=go(a,changed,p,s)
    np.testing.assert_allclose(alter.data.dataset[V].values-expected,[0,0,.81*weight[2],0,0,0],
                               atol=1e-12)


def test_no_fresh_sigma_or_duplicate_actual_donor_is_not_a_weighted_pass(sample):
    a,d,p,_,s=sample
    graph=dict(nodes=[FB,WT],output="weight")
    with pytest.raises(ValueError,match="Missing evidenced output uncertainty"):
        execute_field_graph(graph,platform_registry(),params(a,d,p))
    with pytest.raises(ValueError,match="cannot be counted twice"):
        execute_field_graph(graph,platform_registry(),params(a,d,d,cal=s))
    unnamed=d.copy(deep=True); del unnamed.attrs["source_id"]
    with pytest.raises(ValueError,match="actual contributing fallback source identity"):
        execute_field_graph(graph,platform_registry(),params(a,unnamed,p,cal=s))


def test_unchanged_fallback_has_no_extra_contributor(sample):
    a,d,_,_,_=sample
    full=a.copy(deep=True); full[V].values[[2,5],0,0]=[3.5,5.8]
    # Backup is not used at all by A, so it is still distinct from that
    # unchanged primary when read once as B's peer.
    result=go(full,d,d)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert int(result.data.dataset[V].size)==6
