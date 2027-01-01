import io,zipfile
import numpy as np
import pytest
from netCDF4 import Dataset
from ecodata.interface.registered_conversion import accept_netcdf,member,compatible_netcdf


def archive(raw):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w') as z:z.writestr('input.nc',raw)
    return buffer.getvalue()


def make(path,value=2,origin=0,units='ppm'):
    with Dataset(path,'w') as data:
        data.createDimension('x',2);data.XORIG=origin
        v=data.createVariable('O3','f4',('x',));v.units=units;v[:]=[value,3]
    return path.read_bytes()


def test_current_bytes_retained(tmp_path):
    ref=tmp_path/'reference.nc';raw=make(ref)
    current,report=accept_netcdf(archive(raw),'input.nc',ref)
    assert current==raw and report['reference']==str(ref)


@pytest.mark.parametrize('kwargs',[{'value':7},{'origin':1},{'units':'ppb'}])
def test_mismatch_rejected_without_fixture_fallback(tmp_path,kwargs):
    ref=tmp_path/'reference.nc';make(ref)
    raw=make(tmp_path/'other.nc',**kwargs)
    with pytest.raises(ValueError):accept_netcdf(archive(raw),'input.nc',ref)


def test_missing_member_rejected():
    with pytest.raises(ValueError):member(archive(b'not executed'),'wrong.nc')


def test_structural_contract_accepts_new_values_without_changing_source(tmp_path):
    ref=tmp_path/'reference.nc';original=make(ref)
    raw=make(tmp_path/'new.nc',value=7)
    result=compatible_netcdf(raw,ref)
    assert result['changed_fields']==['O3'] and ref.read_bytes()==original


@pytest.mark.parametrize('kwargs',[{'origin':1},{'units':'ppb'},{'value':float('nan')},{'value':-1}])
def test_structural_contract_rejects_grid_units_nan_negative(tmp_path,kwargs):
    ref=tmp_path/'reference.nc';make(ref)
    raw=make(tmp_path/'new.nc',**kwargs)
    with pytest.raises(ValueError):compatible_netcdf(raw,ref)


def _initial(path, *, field='O3', unit='ppm', concentration=.032, x=-2538., z=19.):
    with Dataset(path, 'w') as nc:
        nc.CAMx_NAME = 'INITIAL'
        axes = ('TSTEP', 'LAY', 'ROW', 'COL')
        for dim in axes:
            nc.createDimension(dim, 1)
        nc.createVariable('X','f8',('COL',))[:] = x
        nc.createVariable('Y','f8',('ROW',))[:] = -1854.
        nc.createVariable('longitude','f8',('ROW','COL'))[:] = -131.5
        nc.createVariable('z','f4',axes)[:] = z
        var = nc.createVariable(field, 'f4', axes)
        var.units = unit
        var[:] = concentration
    return path.read_bytes()


def test_initial_signed_coordinates_are_immutable(tmp_path):
    ref = tmp_path/'ref.nc'
    original = _initial(ref)
    assert compatible_netcdf(original,ref)['changed_fields'] == []
    raw = _initial(tmp_path/'valid.nc',concentration=.04)
    result = compatible_netcdf(raw,ref)
    assert result['changed_fields'] == result['validated_fields'] == ['O3']
    for kwargs in ({'x':-2520.},{'x':np.nan},{'z':20.},{'concentration':-.01}):
        raw = _initial(tmp_path/'invalid.nc',**kwargs)
        with pytest.raises(ValueError):
            compatible_netcdf(raw,ref)


@pytest.mark.parametrize('field,unit',[('O3','mol hr-1'),('O3','ppb'),('UNKNOWN','ppm')])
def test_initial_cannot_modify_unverified_species_or_units(tmp_path,field,unit):
    ref = tmp_path/'ref.nc'
    original = _initial(ref,field=field,unit=unit)
    assert compatible_netcdf(original,ref)['changed_fields'] == []
    raw = _initial(tmp_path/'new.nc',field=field,unit=unit,concentration=.04)
    with pytest.raises(ValueError,match='INITIAL'):
        compatible_netcdf(raw,ref)
