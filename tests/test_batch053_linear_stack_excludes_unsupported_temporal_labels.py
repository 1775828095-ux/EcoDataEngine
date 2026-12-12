"""Do not export an original endpoint under a false different UTC timestamp."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR


def source(interval=False):
    return physical_grid("2025-07-03T01",6,instantaneous=not interval).assign_attrs(workflow_field_name=VAR)


def case(d,t):
    from ecodata.algorithms.contracts import AlgorithmContext
    lat,lon=d.lat.values,d.lon.values
    y,x=np.indices((len(lat),len(lon)))
    mu=xr.Dataset({"humidity":(("lat","lon"),43.+.65*y+.29*x+.014*x*y,
             {"units":"%","data_kind":"continuous","physical_variable":"relative_humidity",
              "spatial_semantics":"grid_estimate","temporal_semantics":"instantaneous","time_basis":"UTC"})},
                 coords={"lat":lat,"lon":lon,"time":t},attrs={"crs":"EPSG:4326","source_id":"independent same-clock humidity"})
    mu.time.attrs.update(timezone="UTC",time_basis="UTC")
    return AlgorithmContext((EcoDataBundle(d),),"feature_stack","continuous",tuple(lat),tuple(lon),
        auxiliaries=(mu,),parameters={"raster_target_times":[str(t)]},model_constraints={"output_unit":"1"})


PLAN=graph(("A","temporal.raster_linear",["source:0"],{}),
           ("select_plane","raster_task.spatial.nearest",["A"],{}),
           ("B","scale.semantic_stack",["select_plane"],{}))


def test_actual_bracket_uses_only_real_original_hourly_donors_and_keeps_raw_ancillary():
    d=source()
    t=d.time.values[2]+np.timedelta64(15,"m")
    c=case(d,t)
    out=run(c,PLAN).data.dataset
    np.testing.assert_allclose(out[VAR],.75*d[VAR].values[2]+.25*d[VAR].values[3],rtol=0,atol=1e-10)
    alt=d.copy(deep=True);alt[VAR].values[2,2,2]+=1.4
    moved=run(replace(c,sources=(EcoDataBundle(alt),)),PLAN).data.dataset
    assert float((moved[VAR]-out[VAR]).values[2,2])==pytest.approx(1.05)
    np.testing.assert_array_equal(out.humidity,moved.humidity)
    nc,_=artifact(out,"checked-original-instant-brackets-for-stack.nc","feature_stack")
    with xr.open_dataset(BytesIO(nc[1])) as z:
        np.testing.assert_array_equal(z.feature_stack,out.feature_stack)
        assert z.time.values==t and z.time.attrs["timezone"]=="UTC"


@pytest.mark.parametrize("fault",["early","late","declared_mean","wrong_clock"])
def test_scoped_stack_only_real_instantaneous_utc_not_endpoint_fill_or_interval_relabel(fault):
    d=source(fault=="declared_mean")
    t=d.time.values[2]+np.timedelta64(15,"m")
    if fault=="early":t=d.time.values[0]-np.timedelta64(1,"h")
    if fault=="late":t=d.time.values[-1]+np.timedelta64(1,"h")
    if fault=="wrong_clock":d.time.attrs["timezone"]="Europe/Paris"
    with pytest.raises(ValueError,match="native UTC anchors bracketing|true instantaneous UTC"):
        run(case(d,t),PLAN)
