"""Automatic sidecar binding and QC recipe enforcement in actual desktop workflows."""
from io import BytesIO

import numpy as np
import xarray as xr

from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner

from test_workflow_qc_uncertainty_recipe import graph, setup


def test_desktop_approved_qc_sigma_binds_without_a_manual_role_and_refuses_changed_modes(tmp_path):
    _, original, peer, actual, sidecar = setup({"k_sigma":6.0,"clip_mode":"nan"})
    dates = np.datetime64("2025-08-15T10:00:00", "ns") + np.arange(40) * np.timedelta64(1,"D")
    def weekly_fixture(ds):
        return ds.drop_vars("time").expand_dims(time=dates).copy(deep=True)
    files = {"source-a.nc":original, "source-b.nc":peer, "sigma.nc":sidecar}
    for name, ds in files.items():
        weekly_fixture(ds).to_netcdf(tmp_path/name)
    scan, _ = Scanner().scan(tmp_path)
    by_file = {}
    for i, row in enumerate(scan["rows"], 1):
        expected = "uncertainty" if row["name"] == "sigma.nc" else "aod"
        ordinal, = (j for j, field in enumerate(row["fields"], 1) if field["name"] == expected)
        by_file[row["name"]] = f"D{i}.F{ordinal}"

    def compile_variant(mode):
        g = graph({"k_sigma":6.0,"clip_mode":mode})
        g["nodes"][0]["parents"] = [by_file["source-a.nc"]]
        g["nodes"][1]["parents"][1] = by_file["source-b.nc"]
        protocol = make_field_workflow_protocol(scan, {"fields":list(by_file.values())}, {}, {})
        assert protocol["binding_status"] == "bound"
        sigma, = (r for r in protocol["sources"] if r["field_id"] == by_file["sigma.nc"])
        assert sigma["binding_use"] == "supporting_resource_only"
        return field_workflow_option({"graph":g}, {"id":"batch002-qc-"+mode,"field_workflow_protocol":protocol})

    matched, wrong = compile_variant("nan"), compile_variant("median")
    assert not matched.get("resource_bindings")
    field_workflows.verify(scan,[matched,wrong])
    assert matched["field_trial_passed"], matched["field_trials"]
    assert not wrong["field_trial_passed"]
    assert any("does not match the actual recipe fingerprint" in x["failure"]["reason"] for x in wrong["field_trials"] if "failure" in x)
    _, payload = field_workflows.selected_result(scan,matched)["files"][0]
    with xr.open_dataset(BytesIO(payload)) as fused:
        sa, sb = sidecar.uncertainty.values, peer.uncertainty.values
        wa, wb = np.where(np.isfinite(actual.aod), 1/sa**2, 0), 1/sb**2
        want = (wa*actual.aod.fillna(0.) + wb*peer.aod)/(wa+wb)
        assert fused.sizes["time"] == len(dates)
        np.testing.assert_array_equal(fused.time, dates)
        np.testing.assert_allclose(fused.aod, np.broadcast_to(want, fused.aod.shape))
        np.testing.assert_allclose(fused.uncertainty, np.broadcast_to(np.sqrt(1/(wa+wb)), fused.uncertainty.shape))
