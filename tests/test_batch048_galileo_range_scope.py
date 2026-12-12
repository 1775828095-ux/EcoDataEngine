"""A detached real-style latent product is not a fraction just because units=1."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run

M="constraint.declared_range_projection"


def test_traceable_galileo_embedding_cannot_be_clipped_as_physical_fraction():
    # Numerical end-to-end optional-backend proof uses the official encoder.
    # This regression covers its serialization/detachment case with no torch dependency.
    data=xr.Dataset({"galileo_embedding":(("feature_y","feature_x","embedding"),
        np.linspace(-.18,.44,2*2*128).reshape(2,2,128),{"units":"1"})},
        coords=dict(feature_y=np.arange(2),feature_x=np.arange(2),embedding=np.arange(128)),
        attrs=dict(crs="EPSG:32610",algorithm="features.galileo_nano",processing_stage="feature_extraction"))
    c=AlgorithmContext((EcoDataBundle(data),),"galileo_embedding","continuous")
    spec=graph(("range",M,["source:0"],dict(target_valid_range=[0.,1.])))
    with pytest.raises(ValueError,match="Galileo latent embeddings are features"):
        run(c,spec)
    # Renaming the learned vector still does not make it a physical fraction.
    renamed=data.rename(galileo_embedding="vegetation_fraction")
    with pytest.raises(ValueError,match="not a measured physical quantity"):
        run(replace(c,sources=(EcoDataBundle(renamed),),variable="vegetation_fraction"),spec)


def test_actual_authorized_fraction_still_clips_only_outside_range_and_exports():
    raw=xr.Dataset({"fvc":(("lat","lon"),np.array([[-.13,.48],[1.08,.72]]),
        {"units":"1","physical_variable":"fractional_vegetation_cover","spatial_semantics":"grid_estimate"})},
        coords=dict(lat=[31.,31.2],lon=[110.,110.2],time=np.datetime64("2025-09-18T14")),
        attrs=dict(crs="EPSG:4326",source_id="separate FVC forecast",source_role="model_estimate"))
    raw.time.attrs.update(time_basis="UTC")
    c=AlgorithmContext((EcoDataBundle(raw),),"fvc","continuous")
    spec=graph(("range",M,["source:0"],dict(target_valid_range=[0.,1.])))
    out=run(c,spec).data.dataset
    expected=np.clip(raw.fvc,0.,1.)
    np.testing.assert_array_equal(out.fvc,expected)
    f,_=artifact(out,"true-fvc-range-projection.nc","fvc")
    with xr.open_dataset(BytesIO(f[1])) as back:
        np.testing.assert_array_equal(back.fvc,expected)
        np.testing.assert_array_equal(back.time,raw.time)
