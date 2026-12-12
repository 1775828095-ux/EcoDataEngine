"""Native uncertainty on a declared pressure axis cannot use shape-only legacy alignment."""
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

V="temperature"
WEIGHT="fusion.uncertainty_weighted"
T=np.datetime64("2025-05-22T07:00","ns")
LEVELS=np.array([1000.,850.,700.])
NEW=np.array([925.,775.])
GRAPH=dict(nodes=[dict(id="a",algorithm=WEIGHT,parents=["source:0","source:1"],parameters={}),
                    dict(id="b",algorithm="vertical.metpy",parents=["a"],parameters=dict(
                        vertical_coordinate="pressure",target_levels=NEW.tolist(),target_vertical_unit="hPa",log_vertical=True))],
           output="b")


def p(number,unit):
    yy,xx=np.indices((2,3))
    values=278.+.5*number+.45*yy+.6*xx+20.*np.log(LEVELS[:,None,None]/850.)
    sigma=(.13+.041*number+.023*yy+.017*xx)*np.array([1.,1.15,1.11])[:,None,None]
    data=xr.Dataset({V:(("pressure","lat","lon"),values,dict(units="K",
                     physical_variable="air_temperature",spatial_semantics="point_estimate",temporal_semantics="instantaneous",time_basis="UTC")),
                     "uncertainty":(("pressure","lat","lon"),sigma,dict(units="K",uncertainty_kind="standard_deviation"))},
        coords=dict(pressure=("pressure",LEVELS,dict(units=unit,standard_name="air_pressure")),
                    lat=[29.6,29.7],lon=[109.3,109.4,109.5],time=T),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=f"true-independent-pressure-channel-{number}"))
    data.time.attrs.update(timezone="UTC")
    return data


def c(a,b):
    return AlgorithmContext(tuple(EcoDataBundle(t) for t in (a,b)),V,"continuous")


def test_native_two_source_pressure_weighting_then_actual_vertical_readback():
    a,b=p(0,"hPa"),p(1,"hPa")
    trace=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c(a,b),GRAPH,auto_bridge=False)
    got=trace.data.dataset
    w1,w2=(s.uncertainty.values**-2 for s in (a,b))
    mid=(w1*a[V]+w2*b[V])/(w1+w2)
    f=(np.log(NEW)-np.log(LEVELS[1:]))/(np.log(LEVELS[:-1])-np.log(LEVELS[1:]))
    expected=f[:,None,None]*mid.values[:-1]+(1-f[:,None,None])*mid.values[1:]
    (_,blob),_=artifact(got,"weighted-vertical-temperature.nc",V)
    with xr.open_dataset(BytesIO(blob)) as ds:
        np.testing.assert_allclose(ds[V],expected)
        np.testing.assert_array_equal(ds.pressure,NEW)
        assert ds.pressure.attrs["units"]=="hPa" and ds.time.values==T
        assert "uncertainty" not in ds


@pytest.mark.parametrize(("bad","msg"), [("Pa","same pressure coordinate scale"),("","explicit pressure coordinate units"),
                ("m","physical pressure coordinate units")])
def test_native_weighted_cannot_mix_equal_raw_labels_on_different_coordinate_support(bad,msg):
    with pytest.raises(ValueError,match=msg):
        execute_field_graph(GRAPH,platform_registry(),c(p(0,"hPa"),p(1,bad)))
