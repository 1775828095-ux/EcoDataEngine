"""A residual estimate uses actual same-pressure observations, not neighbouring heights."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import P, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import CAL_POINTS, FINE, ctx, stations


def test_residual_exact_pressure_checks_independent_donor_without_inventing_profile():
    full=raw_profile()
    raw=full.interp(pressure=P)
    raw.pressure.attrs=full.pressure.attrs
    measured=stations(CAL_POINTS,prefix="independent-pressure-").drop(columns="z").assign(pressure=P,pressure_unit="hPa")
    measured.attrs.update(source_id="independent-measured-pressure",source_role="measured",
                          crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    base=ctx(raw,target=FINE)
    def bind(records, *, scoped=True):
        ds=table_dataset(records,crs="EPSG:4326").assign_attrs(records.attrs)
        if scoped:
            ds=checked_observation_parent(ds,field_metadata={})
        return replace(base,sources=(EcoDataBundle(raw),EcoDataBundle(ds)))
    a=operation("A","fusion.residual",["source:0","source:1"])
    b=pnode("B",("A",))
    original=run(bind(measured),a)
    netcdf(original,scalar=True)
    updated=run(bind(measured.assign(value=measured.value+2.)),a)
    np.testing.assert_allclose(updated.x-original.x,2.)
    exactPa=run(bind(measured.assign(pressure=P*100,pressure_unit="Pa")),a)
    np.testing.assert_allclose(exactPa.x,original.x)
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(bind(measured.assign(pressure=P+10.)),a)
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(bind(measured.drop(columns=["pressure","pressure_unit"]).assign(z=P)),a)
    with pytest.raises(DAGError,match="distinct, identified independent measured station source"):
        same=measured.copy();same.attrs["source_id"]=raw.attrs["source_id"]
        run(bind(same),a)
    with pytest.raises(DAGError,match="scoped independent measured station port"):
        run(bind(measured,scoped=False),a)
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(bind(measured),a,b)
