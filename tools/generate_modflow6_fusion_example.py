"""Deterministic structural example. No measured values or fitted parameters."""
from pathlib import Path
import zipfile
import numpy as np
import xarray as xr


def example(with_reference=False):
    row, col = np.indices((24, 30))
    grid = xr.Dataset(coords={"x": 500050. + np.arange(30)*100, "y": 4100050. + np.arange(24)*100},
                      attrs=dict(crs="EPSG:32618", structure="grid", delr=100., delc=100.,
                                 length_units="METERS", time_units="DAYS", period_length=1., nstp=1,
                                 period_id="steady-example", provenance="synthetic_benchmark"))
    def field(values, unit="m"):
        return ("y","x"), np.broadcast_to(values, row.shape).astype(float), {"units":unit}

    primary = grid.assign_attrs(source_id="map-A", modflow_role="primary")
    primary["top"] = field(20.)
    primary["bottom"] = field(0.)
    primary["initial_head"] = field(9.)
    primary["constant_head"] = field(np.where(col==0,10.,np.where(col==29,8.,np.nan)))
    primary["recharge"] = field(0., "m/day")
    # Two spatially varying maps with shared structure and separate perturbations.
    latent = 2.5 + .45*np.sin(col*.8) + .32*np.cos(row*.9)
    gap = (row % 4 == 2) & (col % 5 == 1)
    primary["hk"] = field(np.where(gap, np.nan, latent + .03*np.cos(row*col)
                                    + (.18 if with_reference else 0)), "m/day")
    donor = latent + .04*np.sin(row+col) - (.30 if with_reference else 0)
    support = grid.assign_attrs(source_id="map-B", modflow_role="support")
    support["k"] = field(np.where(row<12, donor*100, np.nan), "cm/day")
    supplement = grid.assign_attrs(source_id="map-B", modflow_role="supplement")
    supplement["k"] = field(np.where(row>=12, donor*100, np.nan), "cm/day")
    files = {"aquifer.nc":primary, "survey.nc":support, "additional.nc":supplement.isel(y=slice(12,None))}
    if with_reference:
        reference=grid.assign_attrs(source_id="benchmark",modflow_role="reference")
        reference["hydraulic_conductivity"]=field(latent, "m/day")
        files["benchmark.nc"]=reference
    return files


def write(output,with_reference=False):
    output.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(output, "w") as archive:
        for name, ds in example(with_reference).items():
            archive.writestr(zipfile.ZipInfo(name), bytes(ds.to_netcdf(engine="scipy")),
                             compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    write(Path(__file__).resolve().parents[1] / "examples/modflow6/fusion.zip")
    write(Path(__file__).resolve().parents[1] / "examples/modflow6/benchmark.zip", True)
