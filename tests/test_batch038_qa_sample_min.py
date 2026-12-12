
"""Live quality-aware centres can form a sample minimum, never a cell minimum."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch029_qa_native_nearest_snapshot import fixture


def test_077_actual_qa_centre_sample_min_and_not_area():
    c=fixture()
    # Explicit roles are carried by two separate native projected estimates.
    c=replace(c,sources=tuple(EcoDataBundle(s.dataset.assign_attrs(source_role="model_estimate")) for s in c.sources))
    d=c.sources[0].dataset
    y=tuple(d.lat.values.reshape(4,2).mean(1));x=tuple(d.lon.values.reshape(4,2).mean(1))
    g=xr.Dataset(coords={"lat":list(y),"lon":list(x)},attrs={"crs":"EPSG:4326"})
    c=replace(c,target_lat=y,target_lon=x,parameters={**c.parameters,"target_grid":g},
              model_constraints={"unit":d.pm25.attrs["units"]})
    a=dict(id="qa",algorithm="fusion.quality_aware",parents=["source:0","source:1"],parameters={})
    b=dict(id="min",algorithm="spatial.xarray_min",parents=["qa"],parameters={})
    p=UnifiedAlgorithmPipeline(platform_registry())
    def run(c,*nodes):
        report=p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
                           auto_bridge=False,allow_method_replanning=False)
        assert [n["algorithm"] for n in report.report["graph"]["nodes"]]==[n["algorithm"] for n in nodes]
        return report.data.dataset
    pa=run(c,a);out=run(c,a,b)
    expected=pa.pm25.values.reshape(4,2,4,2).min((1,3))
    np.testing.assert_allclose(out.pm25,expected,atol=1e-10)
    assert out.pm25.attrs["spatial_statistic"]=="sample_min"
    assert out.pm25.attrs["spatial_semantics"]=="grid_estimate"
    assert out.time.ndim==0 and out.time.values==pa.time.values and "fusion_uncertainty" not in out
    i,j=np.unravel_index(np.argmin(pa.pm25.values[2:4,2:4]),(2,2))
    donor=d.copy(deep=True);donor.pm25.values[i+2,j+2]-=.82
    changed=replace(c,sources=(EcoDataBundle(donor),c.sources[1]))
    a2=run(changed,a);b2=run(changed,a,b)
    np.testing.assert_allclose(b2.pm25,a2.pm25.values.reshape(4,2,4,2).min((1,3)),atol=1e-10)
    assert float(abs(b2.pm25-out.pm25).max())==pytest.approx(.6548652648925781,abs=1e-12)
    downstream=dict(id="forbidden",algorithm="spatial.conservative",parents=["source:0"],parameters={})
    local=replace(c,sources=(EcoDataBundle(out),),target_lat=tuple(out.lat.values.reshape(2,2).mean(1)),
                  target_lon=tuple(out.lon.values.reshape(2,2).mean(1)),parameters={})
    with pytest.raises(DAGError,match="requires cell_mean or flux"):
        run(local,downstream)
    payload,_=artifact(out,"actual-pm25-sample-min-not-cell-min.nc","pm25")
    with xr.open_dataset(BytesIO(payload[1])) as checked:
        xr.testing.assert_equal(checked.pm25,out.pm25)
        assert checked.pm25.attrs["spatial_statistic"]=="sample_min"
