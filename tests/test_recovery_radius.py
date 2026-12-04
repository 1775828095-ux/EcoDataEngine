import numpy as np
import pytest
import xarray as xr
from pyproj import CRS

from ecodata.core.recovery import coordinate_conflicts, coordinate_value
from ecodata.models.source_catalog import cf_evidence, grid_mapping_evidence, header
from ecodata.recognition import recognise_file


@pytest.mark.parametrize('wkt_key', ['crs_wkt', 'spatial_ref'])
@pytest.mark.parametrize('radius', [6371000, 6378137])
def test_radius_conflicts_with_ellipsoidal_wkt(wkt_key, radius):
    attrs = {wkt_key: CRS(4326).to_wkt(), 'earth_radius': radius}
    result = grid_mapping_evidence('projection', attrs)
    assert 'crs' not in result and 'earth_radius' in result['issue']


@pytest.mark.parametrize('projection', ['longlat', 'merc'])
def test_radius_agrees_with_spherical_wkt_only_at_same_radius(projection):
    sphere = CRS.from_proj4(f'+proj={projection} +R=6371000 +type=crs')
    attrs = dict(crs_wkt=sphere.to_wkt(), earth_radius=6371000)
    assert CRS(grid_mapping_evidence('projection', attrs)['crs']) == sphere
    attrs['earth_radius'] += 1
    result = grid_mapping_evidence('projection', attrs)
    assert 'crs' not in result and 'earth_radius' in result['issue']


def test_float32_radius_cannot_round_the_wkt_ellipsoid_to_match():
    sphere = CRS.from_proj4('+proj=longlat +R=6371000.1 +type=crs')
    attrs = dict(crs_wkt=sphere.to_wkt(), earth_radius=np.float32(6371000))
    result = grid_mapping_evidence('projection', attrs)
    assert 'crs' not in result and 'earth_radius' in result['issue']


@pytest.mark.parametrize('with_wkt', [True, False])
@pytest.mark.parametrize('radius', [0, -1, np.nan, np.inf, True, '6371000', [6371000, 6371000]])
def test_invalid_radius_cannot_identify_crs(radius, with_wkt):
    attrs = dict(grid_mapping_name='latitude_longitude', earth_radius=radius)
    if with_wkt:
        attrs['crs_wkt'] = CRS(4326).to_wkt()
    result = grid_mapping_evidence('projection', attrs)
    assert 'crs' not in result and 'earth_radius' in result['issue']


def test_radius_conflict_is_scoped_to_bound_field_in_netcdf():
    ds = xr.Dataset({
        'bad': ('x', [1.], {'grid_mapping': 'conflicting_mapping'}),
        'good': ('x', [2.], {'grid_mapping': 'valid_mapping'}),
        'conflicting_mapping': ((), 0, dict(grid_mapping_name='latitude_longitude',
                                            crs_wkt=CRS(4326).to_wkt(), earth_radius=6371000)),
        'valid_mapping': ((), 0, dict(grid_mapping_name='latitude_longitude', earth_radius=6371000)),
    })
    raw = bytes(ds.to_netcdf(engine='h5netcdf'))
    rows = cf_evidence(header(raw))
    assert 'crs' not in rows['bad'] and 'earth_radius' in rows['bad']['issue']
    good_crs = CRS(rows['good']['crs'])
    assert good_crs.ellipsoid.semi_major_metre == good_crs.ellipsoid.semi_minor_metre == 6371000
    opened, _ = recognise_file('radius.nc', raw)
    assert coordinate_conflicts(opened, 'bad') == ['crs']
    assert coordinate_value(opened, 'bad', 'crs') is None
    assert CRS(coordinate_value(opened, 'good', 'crs')) == good_crs
