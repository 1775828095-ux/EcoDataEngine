"""Build a retrospective CAPTEX-1 CALMET forcing from ISD, IGRA and WPS static fields."""
from datetime import datetime, timedelta
from pathlib import Path
import gzip
import math
import re
import subprocess
import tarfile
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import captex5_native as cap
else:
    import captex5_native as cap

SURFACE = ("745700-13840", "724210-93814", "724280-14821", "725200-94823", "725280-14733")
UPPER = ("74570", "72520", "72528")
CALMET_SHA = "083a426539d18414ada7b7022eed060a03ececa82aee4d231892776f707a335c"
TEMPLATE_SHA = "e475c3bdb647c0f830bda0bbfbfaca7eb8d9dd27b23bb1a58cfc61758c699f34"
HOURS = [cap.START + timedelta(hours=i-12) for i in range(26)]
SOUNDINGS = [datetime(1983, 9, 18, 0) + timedelta(hours=12*i) for i in range(4)]


def coords(name, ident, lon, lat):
    x, y = cap.PROJ(lon, lat)
    return f"'{name:4s}'   {ident:6d}   {x/1000:10.3f} {y/1000:10.3f}    0"


def opaque_cover(row):
    from ecodata.io.isd_sky import opaque_tenths
    value = opaque_tenths(row)
    return 9999 if value is None else value


def surface_value(row):
    ffo = row[4:15] == "74570013840"
    pressure = re.search(r"MA1\d{6}(\d{5})[15]", row)
    weather = re.search(r"MW1(\d\d)", row)
    if (row[63] + row[69] + row[92] + row[98] != ("1111" if ffo else "5555") or row[75] not in "145"
            or not ((pressure or ffo) and weather) or weather[1] not in {"00", "02", "05"}):
        raise ValueError("Surface flags or omitted precipitation")
    wd = int(row[60:63])
    ws = int(row[65:69])/10
    ceiling = int(row[70:75])
    ceiling = 999 if ceiling == 22000 else round(ceiling/30.48)
    t, dew = int(row[87:92])/10, int(row[93:98])/10
    if ffo:
        # FFO reports sea-level rather than station pressure. Invert the barometric reduction.
        if row[104] != "1" or int(row[46:51]) != 251:
            raise ValueError("FFO elevation or pressure quality")
        p = int(row[99:104])/10 * math.exp(-9.81*251/(287.05*(t+273.15+0.00325*251)))
    else:
        p = int(pressure[1])/10
    if row[64] in {"C", "9"} and ws == 0 and wd == 999:
        wd = 0
    if not (0 <= wd <= 360 and 0 <= ws < 80 and ceiling <= 999
            and -80 < dew <= t < 60 and 800 <= p <= 1060):
        raise ValueError("Invalid ISD observation")
    rh = round(100*math.exp(17.67*dew/(dew+243.5)-17.67*t/(t+243.5)))
    return f"{ws:.3f} {wd:.1f} {ceiling} {opaque_cover(row)} {t+273.15:.3f} {rh} {p:.3f} 0"


def surf(cache, output, isc):
    sites, values = [], {}
    for ident in SURFACE:
        file = cache / (ident + "-1983.gz")
        with gzip.open(file, "rt", encoding="ascii") as stream:
            rows = [line for line in stream if "198309180500" <= line[15:27] <= "198309190600"
                    and line[25:27] == "00"]
        if (len({r[28:41] for r in rows}) != 1 or any(r[4:15] != ident.replace("-", "") for r in rows)
                or [datetime.strptime(r[15:27], "%Y%m%d%H%M") for r in rows] != HOURS):
            raise ValueError("ISD temporal support or coordinates")
        r = rows[0]
        sites.append(coords(r[51:54], int(ident[:5]), int(r[34:41])/1000, int(r[28:34])/1000))
        values[ident] = [surface_value(r) for r in rows]
    forcing = isc.read_text(encoding="ascii").splitlines()[1:]
    if len(forcing) != cap.HOURS:
        raise ValueError("Incomplete forcing")
    for i, line in enumerate(forcing):
        start = cap.START + i*timedelta(hours=1)
        if line[:8] != f"{start:%y%m%d}{start.hour+1:2d}":
            raise ValueError("Mismatched ISC hour")
        wd, ws, temp = float(line[8:17]), float(line[17:26]), float(line[26:32])
        old = values[SURFACE[0]][i+13].split()
        # ISC flow-to bearing becomes meteorological direction-from for CALMET.
        old[0:2] = [f"{ws:.4f}", f"{(wd+180)%360:.4f}"]
        old[4] = f"{temp:.3f}"
        values[SURFACE[0]][i+13] = " ".join(old)
    text = ["SURF.DAT        2.0             NOAA ISD UTC", "   1", "Hourly station reports",
            "NONE    ", f"1983 261 5 1983 262 6 0 {len(sites)}"]
    text.extend(f"{int(k[:5]):8d}" for k in SURFACE)
    for n, t in enumerate(HOURS):
        text.append(t.strftime("%Y %j %H"))
        text.extend(v[n] for v in values.values())
    (output/"SURF.DAT").write_text("\n".join(text)+"\n", encoding="ascii")
    return sites


def sounding(file, ident):
    with ZipFile(file) as z, z.open("USM000"+ident+"-data.txt") as stream:
        for raw in stream:
            if not raw.startswith(b"#"):
                continue
            if raw[13:23] > b"1983 09 19":
                break
            if raw[13:23] < b"1983 09 18":
                continue
            header = raw.decode("ascii")
            t = datetime.strptime(header[13:26], "%Y %m %d %H")
            if t not in SOUNDINGS:
                continue
            if header[7:12] != ident:
                raise ValueError("Unexpected sounding")
            levels = []
            for _ in range(int(header[32:36])):
                row = stream.readline().decode("ascii")
                p, zmsl, temp, wd, ws = (int(row[i:j]) for i, j in (
                    (9, 15), (16, 21), (22, 27), (40, 45), (46, 51)))
                if min(p, zmsl, wd, ws) < 0 or temp < -1000:
                    continue
                if levels and (levels[-1][0] <= p/100 or levels[-1][1] >= zmsl):
                    raise ValueError("Out of order sounding")
                levels.append((p/100, zmsl, temp/10+273.15, wd, ws/10))
                if p <= 50000:
                    break
            if not levels or levels[-1][0] > 500 or levels[0][0] < 900:
                raise ValueError("Insufficient sounding")
            yield t, int(header[55:62])/10000, int(header[63:71])/10000, levels


def upper(cache, output):
    sites, counts = [], []
    for ident in UPPER:
        rows = list(sounding(cache/f"USM000{ident}-data.txt.zip", ident))
        if [r[0] for r in rows] != SOUNDINGS or len({r[1:3] for r in rows}) != 1:
            raise ValueError("Missing 12-hour sounding")
        _, lat, lon, _ = rows[0]
        sites.append(coords("U"+ident[-3:], int(ident), lon, lat))
        text = ["UP.DAT          2.0             IGRA daily 00/12 UTC", "   1",
                "NOAA NCEI IGRA geopotential height, K, direction from true north, m/s", "NONE    ",
                "  1983  261    0 1983  262   12 500.    2    2", "     F    F    F    F"]
        for t, _, _, levels in rows:
            text.append(f"   6201  {int(ident):8d}   {t.year:4d}{t.month:2d}{t.day:2d}{t.hour:2d}{'':35s}{len(levels):5d}")
            counts.append(len(levels))
            text.extend(f"{p:.2f},{z},{k:.2f},{wd},{speed:.2f}" for p,z,k,wd,speed in levels)
        (output/f"U{ident}.DAT").write_text("\n".join(text)+"\n", encoding="ascii")
    return sites, counts


def wps(cache, dataset, lon, lat):
    x, y = np.floor((lon+180)*6).astype(int), np.floor((lat+90)*6).astype(int)
    n = 24 if dataset == "landuse_10m" else 1
    array = np.empty((n,) + x.shape)
    with tarfile.open(cache/f"{dataset}.tar.bz2") as tar:
        for i, j in sorted(set(zip(x.ravel()//120, y.ravel()//120))):
            mask = (x//120 == i) & (y//120 == j)
            name = f"{dataset}/{i*120+1:05}-{i*120+120:05}.{j*120+1:05}-{j*120+120:05}"
            block = np.frombuffer(tar.extractfile(name).read(), dtype="u1" if n == 24 else ">i2")
            array[:, mask] = block.reshape(n, 126, 126)[:, y[mask]%120+3, x[mask]%120+3]
    return array


def geography(cache, output):
    y, x = np.mgrid[0:50, 0:70]
    lon, lat = cap.PROJ((x*20-90)*1000, (y*20-90)*1000, inverse=True)
    terrain = wps(cache, "topo_10m", lon, lat)[0]
    cover = wps(cache, "landuse_10m", lon, lat)
    if (cover.sum(axis=0) < 75).any() or terrain.min() < -100 or terrain.max() > 3000:
        raise ValueError("Bad static field")
    kinds = np.array([10,20,-20,20,20,20,30,30,30,30,40,40,40,40,40,50,62,61,70,80,80,80,80,90])
    land = kinds[cover.argmax(axis=0)]
    lines = ["GEO.DAT         2.0             WPS terrain and dominant USGS class", "   1",
             "CAPTEX 1 retrospective diagnostic", "LCC     ",
             "".join(f"{v:16s}" for v in ("39.8N", "84.05W", "35N", "45N")), "0 0",
             "WGS-84  02-21-2003", f"{70:8d}{50:8d}"+ "".join(f"{k:12.3f}" for k in (-100,-100,20,20)),
             "KM  M   ", "0"]
    lines.extend(" ".join(str(v) for v in row) for row in land[::-1])
    lines.append("1.0")
    lines.extend(" ".join(str(int(v)) for v in row) for row in terrain[::-1])
    lines.extend(["0"]*6)
    (output/"GEO1KM.DAT").write_text("\n".join(lines)+"\n", encoding="ascii")
    return sorted(np.unique(land).tolist()), terrain


def edit(text, settings):
    for key, value in settings.items():
        text, n = re.subn(rf"! *{key} *= *[^!\n]*!", f"! {key} = {value} !", text)
        if n != 1:
            raise ValueError("Template drift: " + key)
    return text


def met_config(template, sites, soundings):
    text = "CAPTEX1 retrospective analysis\nISD and IGRA stations\nWPS static geography\n" + template.replace("\r\n", "\n").split("\n", 3)[3]
    text = re.sub(r"(?m)^.*! SEADAT=.*\n", "", text)
    text = re.sub(r"(?m)^! PS\d+ .*\n", "", text)
    text = re.sub(r"(?m)^! SS\d+ .*\n", "", text)
    text = re.sub(r"(?m)^! US\d+ .*\n", "", text)
    settings = dict(IBYR=1983, IBMO=9, IBDY=18, IBHR=5, IBTZ=0, IRLG=len(HOURS), NOWSTA=0,
                    NPSTA=0, NSSTA=len(sites), IPROG=0, PMAP="LCC", RLAT0="39.8N",
                    RLON0="84.05W", XLAT1="35N", XLAT2="45N", DATUM="WGS-84", NX=70, NY=50,
                    DGRIDKM=20, XORIGKM=-100, YORIGKM=-100, RMAX1=400, RMAX2=400,
                    RMAX3=400, TERRAD=40, LCALGRD="F")
    text = edit(text, settings)
    for old, ident in zip(("UPPWM", "UPALBR", "UPCHH"), UPPER):
        text = text.replace(old+".DAT", "U"+ident+".DAT")
    parts = text.split("INPUT GROUP:")
    for idx, tag, data in ((8, "SS", sites), (9, "US", soundings)):
        items = [f"! {tag}{i+1}  ={v}"+("    10" if tag=="SS" else "")+"  !" for i,v in enumerate(data)]
        parts[idx] = parts[idx].replace("!END!", "\n".join(items)+"\n!END!")
    return "INPUT GROUP:".join(parts)


def execute(reference, folder, model, cfg, digest):
    filename = model+".exe"
    exe = (reference/filename).read_bytes()
    if cap.arl.sha(exe) != digest:
        raise ValueError("Unverified engine")
    (folder/filename).write_bytes(exe)
    result = subprocess.run([str((folder/filename).resolve()), cfg+".INP"], cwd=folder,
                            creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=100)
    (folder/(model+".log")).write_bytes(result.stdout)
    result.check_returncode()
    report = (folder/(cfg+".LST")).read_text(encoding="latin1")
    if "End of run" not in report or not re.search(
            r"LAST DAY/HOUR PROCESSED:\s+Year: 1983\s+Month:\s+9\s+Day: 19\s+Julian day: 262\s+Hour:\s+6\s", report):
        raise ValueError(report[-680:])
    return report


def met(reference, folder, sites, sounding_sites):
    template = (reference/"CMET.INP").read_bytes()
    if cap.arl.sha(template) != TEMPLATE_SHA:
        raise ValueError("Unverified CALMET control")
    (folder/"CMET.INP").write_text(met_config(template.decode("ascii"), sites, sounding_sites), encoding="ascii")
    return execute(reference, folder, "calmet", "CMET", CALMET_SHA)


def puff(reference, folder, inputs, terrain):
    template = (reference/"CPUF.INP").read_bytes()
    if cap.arl.sha(template) != cap.CONTROL_HASH:
        raise ValueError("Wrong CALPUFF template")
    sites, obs = cap.stations(inputs)

    def local_z(x_m, y_m):
        ix, iy = math.floor((x_m/1000 + 100)/20), math.floor((y_m/1000 + 100)/20)
        if not (0 <= ix < 70 and 0 <= iy < 50):
            raise ValueError("Receiver outside analysis domain")
        return int(terrain[iy, ix])

    receivers = []
    for xy in sites.values():
        x, y = cap.PROJ(*xy)
        receivers.append(f"! X = {x/1000:.4f},{y/1000:.4f},{local_z(x,y)},0 ! !END!")
    text = cap.config(template.decode("ascii").replace("\r\n", "\n"), local_z(0, 0), receivers)
    text = text.replace("CALPUFF Demonstration Run", "CAPTEX1 1983 - CALMET diagnostic")
    text = text.replace("! ISCDAT = ISCMET.DAT !", "* ISCDAT =              *")
    text = edit(text, {"METFM": 1, "NZ": 10,
                       "ZFACE": "0.,20.,40.,80.,160.,300.,600.,1000.,1500.,2200.,3000."})
    (folder/"CPUF.INP").write_text(text, encoding="ascii")
    log = execute(reference, folder, "calpuff", "CPUF", cap.ENGINE_HASH)
    if "! METFM = 1 !" not in log or not re.search(r"CALMET\.DAT\s+7\s+CMET\.DAT", log):
        raise ValueError("CALPUFF did not report the expected CALMET input")
    values = cap.parse_output(log, len(sites))
    return list(cap.paired(inputs, values))


CASES = ("grid","blend","reviewed")


def archive_forcing(source, target):
    # Store text without the 4 blank pad columns on CALMET's 8-character NONE line.
    text = source.read_text(encoding="ascii").replace("\nNONE    \n", "\nNONE\n")
    target.write_text(text, encoding="ascii", newline="\n")


def run(reference, inputs, cache, prior, output, evidence, *, workers=3):
    from concurrent.futures import ThreadPoolExecutor
    import json
    import shutil
    if __package__:
        from . import captex5_peaks
    else:
        import captex5_peaks

    output.mkdir(exist_ok=False, parents=True)
    evidence.mkdir(exist_ok=False, parents=True)
    classes, terrain = geography(cache, output)
    soundings, counts = upper(cache, output)

    def solve(case):
        target = output/case
        target.mkdir()
        for f in output.glob("*.DAT"):
            shutil.copyfile(f, target/f.name)
        isc = prior/case/"ISCMET.txt"
        expected = json.loads((prior/case/"run.json").read_text())["sha256"]["ISCMET.DAT"]
        if cap.arl.sha(isc.read_text().replace("\n","\r\n").encode("ascii")) != expected:
            raise ValueError("Input changed since CAPTEX5 review")
        sites = surf(cache, target, isc)
        log = met(reference, target, sites, soundings)
        bridge = cap.arl.sha((target/"CMET.DAT").read_bytes())
        rows = puff(reference, target, inputs, terrain)
        if cap.arl.sha((target/"CMET.DAT").read_bytes()) != bridge:
            raise ValueError("CALMET file changed")
        dst = evidence/case
        dst.mkdir()
        cap.write_csv(dst/"paired.csv", rows)
        archive_forcing(target/"SURF.DAT", dst/"SURF.txt")
        if case == "grid":
            for ident in UPPER:
                archive_forcing(target/f"U{ident}.DAT", evidence/f"U{ident}.txt")
        matches = sum(r["model_pg_m3"]>0 and r["measured_pg_m3"]>0 for r in rows)
        errors = np.asarray([r["model_pg_m3"]-r["measured_pg_m3"] for r in rows])
        hashes = {p.name:cap.arl.sha(p.read_bytes()) for p in sorted(target.iterdir())
                  if p.suffix.lower() in {".dat", ".con", ".inp", ".lst", ".exe"}}
        return dict(case=case, matched_positive=matches, model_positive=sum(r["model_pg_m3"]>0 for r in rows),
                    windows=len(rows), rmse_pg_m3=float(np.sqrt(np.mean(errors**2))),
                    mae_pg_m3=float(np.mean(np.abs(errors))), sha256=hashes,
                    calmet_warnings=[s.strip() for s in log.splitlines() if "reset to " in s],
                    met_end=log.split("LAST DAY/HOUR PROCESSED:")[-1].split("End of run")[0].strip())

    with ThreadPoolExecutor(workers) as pool:
        runs=list(pool.map(solve, CASES))
    for field in ("CMET.INP", "CPUF.INP", "GEO1KM.DAT", *(f"U{k}.DAT" for k in UPPER)):
        if len({r["sha256"][field] for r in runs}) != 1:
            raise ValueError("Unplanned model change: " + field)
    report = dict(mode="CAPTEX1 retrospective CALMET/CALPUFF", sources=SURFACE, upper=UPPER,
                  sounding_levels=counts, land_types=classes, met_hours=len(HOURS), runs=runs,
                  archive_sha256={p.name:cap.arl.sha(p.read_bytes()) for p in cache.glob("*")
                          if p.name in [k+"-1983.gz" for k in SURFACE]+["USM000"+k+"-data.txt.zip" for k in UPPER]
                          +["landuse_10m.tar.bz2","topo_10m.tar.bz2"]})
    (evidence/"receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    captex5_peaks.main(evidence)


if __name__ == "__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","inputs","cache","prior","output","evidence"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
