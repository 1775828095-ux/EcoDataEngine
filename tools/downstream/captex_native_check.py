"""Run the official 1990 CALPUFF demo in an empty directory, excluding bundled model outputs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from pathlib import Path
import subprocess
from zipfile import ZipFile

# Allow only the exact 5 archived CALPUFF.org EPA packages used for this run.
ARCHIVES = {
    'CALMET_v5.8.4.zip': 'a426c4d9d3e498d507fca2ab575889b312142ce3d9488534d3358b730a963ea4',
    'CALMET_v5.8.5.zip': 'f94f8e107af424e52478fd87ecc6c28319ac93197b169f4a5b602c170bf12241',
    'CALPUFF_v5.8.4.zip': 'b2f4c48622629caf322e516d51683291d1c862adf83f2846504b892f98c8591e',
    'CALPUFF_v5.8.5.zip': 'b0755f287a383f99d60ac159b60b9a48773b6e9870cc35ae9b270fe64f7ab1bb',
    'CALPOST_v6.221.zip': 'ef5b77d799af175d15622d04c02a3ae87014cdf65849ccb5f79883e917708442',
}
MET = 'GEO1KM.DAT SURF.DAT UPALBR.DAT UPCHH.DAT UPPWM.DAT 4007.DAT PRECIP.DAT MM4.DAT'.split()


def files(folder, names):
    return {name: sha256((folder/name).read_bytes()).hexdigest() for name in names}


def prepare(source, folder):
    folder.mkdir(parents=True, exist_ok=False)
    with ZipFile(source) as bundle:
        for name, digest in ARCHIVES.items():
            pkg = bundle.read('official_archives/'+name)
            if sha256(pkg).hexdigest() != digest:
                raise ValueError(f'Unexpected archive: {name}')
            model = name.split('_')[0]
            if model == 'CALPOST':
                prefix, allowed = 'CALPOST/', ['Calpost.inp', 'calpostl.exe']
            elif name.endswith('4.zip'):
                prefix = model + '/DEMO/'
                allowed = MET if model == 'CALMET' else ['OZONE.DAT']
            else:
                prefix = name[:-4] + '/CODE/'
                allowed = [model.lower()+'.exe', 'CMET.INP' if model == 'CALMET' else 'CPUF.INP']
            with ZipFile(BytesIO(pkg)) as z:
                for filename in allowed:
                    (folder/filename).write_bytes(z.read(prefix+filename))


def wind_fields(east, north):
    """CALMET RDUP IFMT=1. Write true wind-from bearing and m/s as in the demo."""
    speed = math.hypot(east, north)
    if not math.isfinite(speed) or round(speed) >= 999:
        raise ValueError('Invalid UP wind')
    bearing = round(math.degrees(math.atan2(-east, -north))) % 360 or 360
    return f'{bearing if round(speed) else 0:3d}/{round(speed):3d}'


def verify_sounding(path):
    """Exercise the writer without modifying the physics of the reference case."""
    original = path.read_bytes()
    lines = original.decode('ascii').splitlines(keepends=True)
    if not lines[0].startswith('UP.DAT') or lines[4].split()[-1] != '1':
        raise ValueError('Expected original slash format')
    n, remaining, count, retained = 0, 0, 0, 0
    for k in range(6, len(lines)):
        body = lines[k].rstrip('\r\n')
        if not remaining:
            if len(body) != 70 or not body.startswith('   6201'):
                raise ValueError('Missing sounding header')
            remaining = int(body[65:70])
            n += 1
            continue
        pieces = min(4, remaining)
        if len(body) != pieces*29:
            raise ValueError('Truncated UP record')
        remaining -= pieces
        for i in range(22, len(body), 29):
            wd, ws = map(int, body[i:i+7].split('/'))
            if wd == 999 or ws == 999 or ws == 0 or wd == 0:
                retained += 1
                continue
            a = math.radians(wd)
            packed = wind_fields(-ws*math.sin(a), -ws*math.cos(a))
            lines[k] = lines[k][:i] + packed + lines[k][i+7:]
            count += 1
    regenerated = ''.join(lines).encode('ascii')
    if remaining or not count or regenerated != original:
        raise ValueError('Unexpected UP round trip')
    path.write_bytes(regenerated)
    return dict(profiles=n, wind_pairs=count, retained=retained)


def run(source, folder):
    prepare(source, folder)
    up = {p.name: verify_sounding(p) for p in sorted(folder.glob("UP*.DAT"))}
    stages = []
    for program, config, inputs, output in [
        ('calmet.exe', 'CMET.INP', MET, 'CMET.DAT'),
        ('calpuff.exe', 'CPUF.INP', ['CMET.DAT', 'OZONE.DAT'], 'CPUF.CON'),
        ('calpostl.exe', 'Calpost.inp', ['CALPUFF.CON'], 'CALPOST.LST'),
    ]:
        if program == 'calpostl.exe':
            (folder/'CALPUFF.CON').write_bytes((folder/'CPUF.CON').read_bytes())
        if (folder/output).exists():
            raise FileExistsError(output)
        hashes = files(folder, [program, config, *inputs])
        result = subprocess.run([str((folder/program).resolve()), config], cwd=folder,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=180, check=True)
        (folder/(program+'.log')).write_bytes(result.stdout)
        size = (folder/output).stat().st_size
        if not size or hashes != files(folder, hashes):
            raise ValueError('Empty output or input modified')
        if stages and hashes[inputs[0]] != stages[-1]['output_sha256']:
            raise ValueError('Broken chain')
        stages.append(dict(command=f'{program} {config}', inputs=hashes, exit_code=result.returncode,
                           output=output, bytes=size, output_sha256=files(folder, [output])[output]))
    for log in ['CMET.LST', 'CPUF.LST']:
        if 'End of run' not in (folder/log).read_text(encoding='latin1'):
            raise ValueError('Incomplete run')
    summary = (folder/'CALPOST.LST').read_text(encoding='latin1').split('SUMMARY SECTION')[-1]
    match = re.search(r'GRIDDED\s+([\d.E+-]+)\s+\((1990,009,\d+)\)\s+RANK\s+1\s+1\s+HOUR', summary)
    if not match or 'SO2' not in summary or '(ug/m**3)' not in summary:
        raise ValueError('Invalid demo summary')
    report = dict(upper=up, peak_so2_ug_m3=float(match[1]), peak_start=match[2],
                  case='New England 1990-01-09, official hypothetical source', captex_runs=0,
                  source_packages=ARCHIVES, stages=stages)
    (folder/'receipt.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('fresh_directory', type=Path)
    args = p.parse_args()
    run(args.bundle, args.fresh_directory)
