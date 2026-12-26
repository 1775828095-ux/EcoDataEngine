"""Audit a release-hour CAPTEX AWRF frame. Diagnostic winds only, no fake sounding heights."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import captex_inputs as arl, captex_geometry as geo, captex_surface as surface
else:
    import captex_inputs as arl
    import captex_geometry as geo
    import captex_surface as surface


def obtain(folder, cache, n):
    src = folder / f'headers{n}'
    meta = json.loads((src/'size.json').read_bytes())
    start, stride, inventory = arl.parse_header((src/'000.dat').read_bytes())
    when = datetime.strptime('1983'+arl.RELEASES[n][0], '%Y%m%d%H%M')
    hour = (when-start)//arl.HOUR
    idx = (src/f'{hour:03d}.dat').read_bytes()
    if (arl.parse_header(idx) != (start+arl.HOUR*hour, stride, inventory)
            or meta['url'] != arl.MET.format(n) or not 0 <= hour < meta['bytes']//stride):
        raise ValueError('Unexpected release time or archive')
    path = cache/f'release{n}.dat'
    if path.exists():
        raw = path.read_bytes()
    else:
        import requests
        parts = []
        chunk = 8*1024*1024
        with requests.Session() as session:
            for b in range(0, stride, chunk):
                data, size = arl.request(session, meta['url'], hour*stride+b, min(chunk, stride-b))
                if size != meta['bytes']:
                    raise ValueError('Archive changed')
                parts.append(data)
        raw = b''.join(parts)
    if len(raw) != stride or raw[:arl.INDEX] != idx or not raw.startswith((folder/f'sample{n}.dat').read_bytes()):
        raise ValueError('Release frame does not match previous sample')
    if not path.exists():
        with path.open('xb') as stream:
            stream.write(raw)
    return raw


def decode_levels(raw):
    header = raw[:arl.INDEX]
    _, stride, (_, levels) = arl.parse_header(header)
    if len(raw) != stride or len(levels) != 44:
        raise ValueError('Unexpected release frame length')
    idx = 158
    offset = size = surface.RECORD
    for k, (eta, fields) in enumerate(levels):
        idx += 8
        values = {}
        for key in fields:
            label = header[:10] + f'{k:2d}'.encode() + header[12:14] + key.encode()
            values[key] = surface.decode(raw[offset:offset+size], label, int(header[idx+4:idx+7]))
            idx += 8
            offset += size
        yield float(eta), values


def unweight(flux_u, flux_v, mass_u, mass_v, map_u, map_v, gamma):
    """ARW-STILT Eq. 5 applied at faces. Interval means divided by snapshot masses are estimates."""
    nx, ny = gamma.shape[1], gamma.shape[0]
    for arr in (flux_u, flux_v, mass_u, mass_v, map_u, map_v):
        if arr.shape != (ny+1, nx+1) or not np.isfinite(arr).all():
            raise ValueError('Wrong or nonfinite staggered field')
    if any((a <= 0).any() for a in (mass_u, mass_v, map_u, map_v)) or not np.isfinite(gamma).all():
        raise ValueError('Invalid mass, map factor or angle')
    u = (flux_u * map_u / mass_u)[:-1, :]
    v = (flux_v * map_v / mass_v)[:, :-1]
    ug = (u[:, 1:] + u[:, :-1])*0.5
    vg = (v[1:, :] + v[:-1, :])*0.5
    east = ug*np.cos(gamma) + vg*np.sin(gamma)
    north = vg*np.cos(gamma) - ug*np.sin(gamma)
    np.testing.assert_allclose(np.hypot(east, north), np.hypot(ug, vg), atol=1e-11, rtol=0)
    return ug, vg, east, north


def grid():
    y, x = np.mgrid[1:geo.NY+1, 1:geo.NX+1]
    lon, lat = geo.PROJ(geo.CX + geo.STEP*(x-geo.GRID[7]),
                        geo.CY + geo.STEP*(y-geo.GRID[8]), inverse=True)
    gamma = np.deg2rad(geo.PROJ.get_factors(lon, lat).meridian_convergence)
    # Independent angle from the projected direction of geographic north.
    x0, y0 = geo.PROJ(lon, lat-1e-5)
    x1, y1 = geo.PROJ(lon, lat+1e-5)
    np.testing.assert_allclose(gamma, np.arctan2(x0-x1, y1-y0), atol=1e-8, rtol=0)
    return lon, lat, gamma


def convert(raw, n, output):
    import xarray as xr
    stamp = arl.parse_header(raw[:arl.INDEX])[0]
    geo.check_maps(raw)
    lon, lat, gamma = grid()
    frames = decode_levels(raw)
    _, s = next(frames)
    masses = s['MUBA'] + s['MUPE']
    residuals = []
    for key, axis in [('MUU0', 1), ('MUV0', 0)]:
        # Exclude external faces and ARL padding.
        error = s[key] - (masses + np.roll(masses, 1, axis=axis))*0.5
        residuals.append(float(np.abs(error[1:-1, 1:-1]).max()))
    east, north, levels = [], [], []
    for eta, layer in frames:
        ug, vg, u, v = unweight(layer['UWND'], layer['VWND'], s['MUU0'], s['MUV0'],
                                  s['MSFU'], s['MSFV'], gamma)
        if not levels:
            corr = [np.corrcoef(x.ravel(), s[k][:-1, :-1].ravel())[0, 1]
                    for x, k in [(ug, 'U10M'), (vg, 'V10M')]]
        levels.append(eta)
        east.append(u.astype('f4'))
        north.append(v.astype('f4'))
    if len(levels) != 43 or not np.all(np.diff(levels)<0) or levels[-1] != 0.0:
        raise ValueError('Changed WRF vertical inventory')
    dims = ('arl_level', 'y', 'x')
    ds = xr.Dataset({'east_estimate': (dims, np.stack(east), {'units': 'm s-1'}),
                     'north_estimate': (dims, np.stack(north), {'units': 'm s-1'})},
                    coords={'arl_level': levels, 'longitude': (('y','x'), lon), 'latitude': (('y','x'), lat)},
                    attrs={'source': arl.MET.format(n), 'time_utc': stamp.isoformat()+'Z',
                           'status': 'DIAGNOSTIC_ONLY_NO_CALMET',
                           'note': 'Mass flux / instantaneous mass. Level labels are not altitude.'})
    if output.exists():
        raise FileExistsError(output)
    ds.to_netcdf(output, engine='scipy')
    with xr.open_dataset(output, engine='scipy') as check:
        xr.testing.assert_identical(ds, check.load())
    speed = np.hypot(ds.east_estimate.values, ds.north_estimate.values)
    return dict(release=n, time_utc=ds.attrs['time_utc'], frame_sha256=arl.sha(raw),
                levels=len(levels), vectors=speed.size, max_speed_ms=round(float(speed.max()), 5),
                first_layer_max_ms=round(float(speed[0].max()), 5),
                u10_grid_r=round(float(corr[0]), 6), v10_grid_r=round(float(corr[1]), 6),
                max_mu_u_diff_pa=round(residuals[0],3), max_mu_v_diff_pa=round(residuals[1],3),
                readback='PASS', status=ds.attrs['status'])


def main(folder, cache, output):
    cache.mkdir(exist_ok=True, parents=True)
    rows = []
    for n in arl.RELEASES:
        rows.append(convert(obtain(folder, cache, n), n, cache/f'wind{n}.nc'))
        print(rows[-1], flush=True)
    with output.open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'cache', 'output'):
        parser.add_argument(arg, type=Path)
    main(**vars(parser.parse_args()))
