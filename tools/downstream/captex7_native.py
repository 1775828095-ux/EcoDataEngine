"""CAPTEX 1. Extend the frozen three-way comparison to the first 24 h, UTC."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import captex5_compare as fixed, captex6_native as c
else:
    import captex5_compare as fixed
    import captex6_native as c

native = c.cap
HOUR = native.arl.HOUR
# The volume source uses a repeating 24-hour profile. Never repeat the release.
HOURS = 24
class Release:
    def __init__(self, number):
        if number not in (1, 3):
            raise ValueError("Only full-hour releases 1 and 3 verified")
        self.number = number
        stamp, self.lat, self.lon, self.kg = native.arl.RELEASES[number]
        self.start = datetime.strptime("1983"+stamp, "%Y%m%d%H%M")
        self.end = self.start + HOURS*HOUR
        self.warmup = 12 if number == 1 else 14
        self.clock = [self.start + i*HOUR for i in range(-self.warmup, HOURS+1)]
        self.surface = c.SURFACE
        self.sondes = [self.start.replace(hour=0) + i*12*HOUR for i in range(5)]
        with (ROOT/"captex.csv").open(encoding="utf8") as file:
            self.sha = next(r["obs_sha256"] for r in csv.DictReader(file) if int(r["release"]) == number)


ROOT = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
POLICY = "b83dd1073d6cebf8561bfe3debaa68dbbf6f0905363d8f3b3680b04d30f634f1"


def verified(path, digest):
    data = path.read_bytes()
    if native.arl.sha(data) != digest:
        raise ValueError(f"Unverified input {path.name}")
    return data


def receivers(inputs, event):
    data = verified(inputs / f"captex{event.number}.txt", event.sha)
    raw, _ = native.arl.receivers(data)
    rows = {k: v for k, v in raw.items() if k[1] >= event.start and k[1]+k[2]*HOUR <= event.end}
    ids = {k[0] for k in rows}
    sites = {}
    for line in data.decode("ascii").splitlines()[2:]:
        parts = line.split()
        if parts and parts[-1] in ids:
            sites[parts[-1]] = (float(parts[6]), float(parts[5]))
    return dict(sorted(sites.items())), rows


def surface_value(row, donors):
    # MW1 codes 10/45 are mist/fog. Keep the source codes intact and reject
    # contrary rain evidence. The last CALMET field is precipitation only.
    if not re.search(r"MW1(?:10|45)[15]", row):
        return c.surface_value(row)
    if any(int(v) for v in re.findall(r"AA[1-4]\d{2}(\d{4})",row)):
        raise ValueError("Nonzero precipitation in fog report")
    ffo = row[4:15] == "74570013840"
    pressure = re.search(r"MA1\d{6}(\d{5})[15]",row)
    if (row[63]+row[69]+row[92]+row[98] != ("1111" if ffo else "5555")
            or row[75] not in "145" or not (pressure or ffo)):
        raise ValueError("Invalid mist observation")
    wd, ws = int(row[60:63]), int(row[65:69])/10
    if row[64] in {"C", "9"} and ws == 0 and wd == 999:
        wd = 0
    ceiling = int(row[70:75])
    ceiling = 999 if ceiling == 22000 else round(ceiling/30.48)
    t, dew = int(row[87:92])/10, int(row[93:98])/10
    if ffo:
        if row[104] != "1" or int(row[46:51]) != 251:
            raise ValueError("FFO pressure or elevation mismatch")
        p = int(row[99:104])/10 * math.exp(-9.81*251/(287.05*(t+273.15+0.00325*251)))
    else:
        p = int(pressure[1])/10
    if not (0 <= wd <= 360 and 0 <= ws < 80 and ceiling <= 999
            and -80 < dew <= t < 60 and 800 <= p <= 1060):
        raise ValueError("Out-of-range fog observation")
    rh = round(100*math.exp(17.67*dew/(dew+243.5)-17.67*t/(t+243.5)))
    return f"{ws:.3f} {wd:.1f} {ceiling} {c.opaque_cover(row)} {t+273.15:.3f} {rh} {p:.3f} 0"


def reports(cache, event):
    stamps = {t.strftime("%Y%m%d%H%M") for t in event.clock}
    stations, original = [], []
    for code in event.surface:
        with gzip.open(cache / f"{code}-1983.gz", "rt", encoding="ascii") as f:
            rows = [r for r in f if r[15:27] in stamps]
        if ([datetime.strptime(r[15:27], "%Y%m%d%H%M") for r in rows] != event.clock
                or any(r[4:15] != code.replace("-", "") for r in rows) or len({r[28:41] for r in rows}) != 1):
            raise ValueError("Missing or displaced surface record")
        r = rows[0]
        stations.append(c.coords(r[51:54], int(code[:5]), int(r[34:41])/1000, int(r[28:34])/1000))
        original.append(rows)
        if code == c.SURFACE[0]:
            aux = np.asarray([fixed.decode_record(r) for r in rows[-(HOURS+1):]])
    series = [[surface_value(r, [original[1][i], original[2][i]]) for i,r in enumerate(rows)]
              for rows in original]
    return stations, series, aux


def grid(inputs, event):
    lon, lat, gamma = native.upper.grid()
    dist = np.hypot((lon+84.05)*np.cos(np.deg2rad(39.8)), lat-39.8)
    j = np.unravel_index(np.argmin(dist), dist.shape)
    cos, sin = np.cos(gamma[j]), np.sin(gamma[j])
    result, hashes = [], {}
    with (ROOT/"captex_surface.csv").open(encoding="utf8") as f:
        proof = {r["time_utc"]: r["sha256"] for r in csv.DictReader(f) if int(r["release"]) == event.number}
    directory = inputs/f"headers{event.number}"
    first, _, _ = native.arl.parse_header((directory/"000.dat").read_bytes())
    for i in range(HOURS+1):
        instant = event.start+i*HOUR
        key = instant.isoformat()+"Z"
        name = f"{(instant-first)//HOUR:03d}.dat"
        header = (directory/name).read_bytes()
        if native.arl.parse_header(header)[0] != instant:
            raise ValueError("Displaced ARL hour")
        raw = verified(inputs/f"surface{event.number}"/name, proof[key])
        hashes[key] = proof[key]
        s = native.surface.unpack(raw, header)
        u, v = s["U10M"][j], s["V10M"][j]
        result.append([u*cos+v*sin, v*cos-u*sin, s["T02M"][j]])
    data = np.asarray(result)
    if not np.isfinite(data).all() or not ((200 < data[:, 2]) & (data[:, 2] < 330)).all():
        raise ValueError("Invalid grid field")
    return data, hashes


def weather(raw, station):
    prior = json.loads(verified(ROOT/"captex5/review.json", POLICY))
    if prior["wind_blend"] or not prior["temperature_blend"]:
        raise ValueError("Unexpected review")
    if raw.shape != (25, 3) or station.shape != raw.shape or not np.isfinite([raw, station]).all():
        raise ValueError("Expected 25 aligned wind vectors and temperatures")
    blend = .5*(raw+station)
    return dict(grid=raw, blend=blend, reviewed=np.column_stack([raw[:, :2], blend[:, 2]]))


def surf(folder, name, fields, station, event):
    # Preserve the original ISC precision, without deriving an unused stability class.
    first = list(station[0])
    for i, (a, b) in enumerate(zip(fields, fields[1:])):
        east, north, temperature = .5*(a+b)
        bearing = round(math.degrees(math.atan2(east, north)) % 360, 4)
        row = first[i+event.warmup+1].split()
        row[:2] = [f"{math.hypot(east, north):.4f}", f"{(bearing+180)%360:.4f}"]
        row[4] = f"{round(temperature, 1):.3f}"
        first[i+event.warmup+1] = " ".join(row)
    begin, end = event.clock[0], event.end
    lines = ["SURF.DAT        2.0             NOAA ISD UTC", "   1", "Hourly station reports",
             "NONE    ", f"{begin:%Y %j} {begin.hour} {end:%Y %j} {end.hour} 0 {len(station)}"]
    lines.extend(f"{int(k[:5]):8d}" for k in event.surface)
    for i, date in enumerate(event.clock):
        lines.extend([date.strftime("%Y %j %H"), first[i], *(v[i] for v in station[1:])])
    old = (ROOT/"captex6"/name/"SURF.txt").read_text(encoding="ascii").splitlines()
    if event.number == 1:
        # Only the fourth station field changed in the corrected 13-hour input.
        for i, (new, previous) in enumerate(zip(lines[5:len(old)], old[5:], strict=True), 5):
            a, b = new.split(), previous.split()
            if i >= 10 and (i-10) % 6 and len(a) == len(b) == 8:
                a[3] = b[3]
            if a != b:
                raise ValueError(f"Input drift over original 13 hours ({name}, line {i+1})")
    (folder/"SURF.DAT").write_text("\n".join(lines)+"\n", encoding="ascii")


def upper(cache, folder, event):
    sites, counts = [], []
    for code in c.UPPER:
        path = cache/f"USM000{code}-data.txt.zip"
        series, coords = [], set()
        with ZipFile(path) as z, z.open(f"USM000{code}-data.txt") as stream:
            for line in stream:
                if not line.startswith(b"#") or line[13:23] < event.sondes[0].strftime("%Y %m %d").encode():
                    continue
                if line[13:23] > event.sondes[-1].strftime("%Y %m %d").encode():
                    break
                stamp = datetime.strptime(line[13:26].decode(), "%Y %m %d %H")
                if stamp not in event.sondes:
                    continue
                if line[7:12] != code.encode():
                    raise ValueError("Radio station changed")
                coords.add((int(line[55:62])/10000, int(line[63:71])/10000))
                levels = []
                for _ in range(int(line[32:36])):
                    row = stream.readline()
                    p, h, t, wd, ws = [int(row[i:j]) for i,j in
                                       ((9,15), (16,21), (22,27), (40,45), (46,51))]
                    if min(p,h,wd,ws) < 0 or t < -1000:
                        continue
                    if wd > 360 or (levels and (levels[-1][0] <= p or levels[-1][1] >= h)):
                        raise ValueError("Bad wind or level")
                    levels.append((p,h,t,wd,ws))
                    if p <= 50000:
                        break
                if not levels or levels[0][0] < 90000 or levels[-1][0] > 50000:
                    raise ValueError(f"Insufficient sounding for {code} at {stamp}")
                series.append((stamp, levels))
        if len(coords) != 1 or [t for t,_ in series] != event.sondes:
            raise ValueError("Displaced or missing 12-hour sounding")
        lat, lon = coords.pop()
        sites.append(c.coords("U"+code[-3:], int(code), lon, lat))
        text = ["UP.DAT          2.0             IGRA daily 00/12 UTC", "   1",
                "NOAA NCEI IGRA geopotential height, K, direction from true north, m/s", "NONE    ",
                f"  {event.sondes[0]:%Y  %j}    0 {event.sondes[-1]:%Y  %j}    0 500.    2    2",
                "     F    F    F    F"]
        for stamp, levels in series:
            counts.append(len(levels))
            text.append(f"   6201  {int(code):8d}   {stamp.year:4d}{stamp.month:2d}{stamp.day:2d}{stamp.hour:2d}{'':35s}{len(levels):5d}")
            text.extend(f"{p/100:.2f},{h},{t/10+273.15:.2f},{wd},{ws/10:.2f}" for p,h,t,wd,ws in levels)
        (folder/f"U{code}.DAT").write_text("\n".join(text)+"\n",encoding="ascii")
    return sites, counts


def execute(ref, folder, engine, tag, digest, event):
    exe = folder/(engine+".exe")
    exe.write_bytes(verified(ref/exe.name, digest))
    res = subprocess.run([str(exe.resolve()), tag+".INP"], cwd=folder, timeout=140,
                         creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (folder/(engine+".log")).write_bytes(res.stdout)
    res.check_returncode()
    text = (folder/(tag+".LST")).read_text(encoding="latin1")
    match = re.search(r"LAST DAY/HOUR PROCESSED:\s+Year:\s+(\d+)\s+Month:\s+(\d+)\s+Day:\s+(\d+)\s+Julian day:\s+(\d+)\s+Hour:\s+(\d+)", text)
    if ("End of run" not in text or not match or list(map(int,match.groups())) != [
            event.end.year, event.end.month, event.end.day, event.end.timetuple().tm_yday, event.end.hour]
            or any(t in text for t in ("QA ALERT", "FATAL", "ERROR in subr."))):
        raise ValueError(engine + " failed: " + text[-680:])
    return text


def controls(ref, output, sites, sondes, receptors, terrain, event):
    def local_z(x, y):
        i, j = math.floor((x/1000+100)/20), math.floor((y/1000+100)/20)
        if not (0 <= i < 70 and 0 <= j < 50):
            raise ValueError("Receiver outside domain")
        return int(terrain[j, i])

    template = verified(ref/"CMET.INP", c.TEMPLATE_SHA).decode("ascii")
    begin = event.clock[0]
    met = c.edit(c.met_config(template, sites, sondes),
                 dict(IBMO=begin.month, IBDY=begin.day, IBHR=begin.hour, IRLG=len(event.clock)))
    met = met.replace("CAPTEX1 retrospective", f"CAPTEX{event.number} retrospective")
    (output/"CMET.INP").write_text(met, encoding="ascii")
    coords = []
    for lon, lat in receptors.values():
        x, y = native.PROJ(lon, lat)
        coords.append(f"! X = {x/1000:.4f},{y/1000:.4f},{local_z(x,y)},0 ! !END!")
    template = verified(ref/"CPUF.INP", native.CONTROL_HASH).decode("ascii").replace("\r\n", "\n")
    puff = native.config(template, local_z(0,0), coords)
    puff = puff.replace("CALPUFF Demonstration Run", f"CAPTEX {event.number} first 24 hours")
    x,y = native.PROJ(event.lon,event.lat)
    if event.number != 1:
        label = f"! SRCNAM = CAPTEX{event.number} !"
        variation = ",".join("1" if event.start.hour <= h < event.start.hour+3 else "0" for h in range(24))
        source = f"{label} ! X = {x/1000:.5f},{y/1000:.5f},10,{local_z(x,y):.2f},1,1,{event.kg*1000/10800:.9f} ! !END!"
        timing = f"{label} ! IVARY = 1 ! ! PMCH = {variation} ! !END!"
        puff, n = re.subn(r"(?m)^! SRCNAM = CAPTEX1 ! ! X = .*", source, puff)
        puff, m = re.subn(r"(?m)^! SRCNAM = CAPTEX1 ! ! IVARY = .*", timing, puff)
        if n!=1 or m!=1:
            raise ValueError("Incomplete release mapping")
    puff = puff.replace("! ISCDAT = ISCMET.DAT !", "* ISCDAT =              *")
    if HOURS != 24 or event.end-event.start != 24*HOUR:
        raise ValueError("No repeating daily release allowed")
    puff = c.edit(puff, dict(METFM=1, NZ=10, IRLG=HOURS,
        IBMO=event.start.month, IBDY=event.start.day, IBHR=event.start.hour+1,
        ZFACE="0.,20.,40.,80.,160.,300.,600.,1000.,1500.,2200.,3000."))
    (output/"CPUF.INP").write_text(puff, encoding="ascii")


def concentrations(log, count, event, *, hours=HOURS):
    if "! METFM = 1 !" not in log or not re.search(r"CALMET\.DAT\s+7\s+CMET\.DAT", log):
        raise ValueError("Missing CALMET meteorology")
    rows = []
    lines = log.splitlines()
    for n, line in enumerate(lines):
        if "DISCRETE RECEPTOR CONCENTRATIONS" not in line:
            continue
        expected = event.start + (len(rows)+1)*HOUR
        if ("(ng/m**3)" not in line or lines[n+1].split() != ["Receptor", "No.", "PMCH"]
                or list(map(int, re.findall(r":\s*(\d+)", line))) != [
                    expected.year, expected.month, expected.day, expected.timetuple().tm_yday, expected.hour]):
            raise ValueError("Mismatched time, units or substance")
        values = []
        for i in range(count):
            label, value = lines[n+2+i].split()
            if int(label) != i+1 or not 0 <= float(value) < float("inf"):
                raise ValueError("Invalid concentration or receiver")
            values.append(float(value)*1000.)
        rows.append(values)
    if hours not in (12, HOURS) or len(rows) != hours or event.end-event.start != hours*HOUR:
        raise ValueError("Incomplete receptor output")
    return np.asarray(rows)


def pairs(sites, observed, field, event):
    ids = {s:i for i,s in enumerate(sites)}
    if field.shape != (HOURS, len(ids)):
        raise ValueError("Wrong concentration shape")
    for (site, time, duration), measured in sorted(observed.items()):
        if not (event.start <= time and time+duration*HOUR <= event.end and duration in (3,6) and not (time-event.start)%HOUR):
            raise ValueError("Cannot score partial windows")
        offset = (time-event.start)//HOUR
        values = field[offset:offset+duration, ids[site]]
        yield dict(station=site, start_utc=time.isoformat()+"Z", hours=duration,
                   measured_pg_m3=measured, model_pg_m3=float(values.mean()))


def stats(rows):
    error = np.array([r["model_pg_m3"]-r["measured_pg_m3"] for r in rows])
    return dict(stations=len({r["station"] for r in rows}), windows=len(rows),
                measured_positive=sum(r["measured_pg_m3"] > 0 for r in rows),
                modeled_positive=sum(r["model_pg_m3"] > 0 for r in rows),
                matched_positive=sum(r["model_pg_m3"]>0 and r["measured_pg_m3"]>0 for r in rows),
                rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))


def review(name, rows, *, corrected=False):
    with (ROOT/"captex6"/name/"paired.csv").open(encoding="utf8") as f:
        old = {(r["station"],r["start_utc"],int(r["hours"])): (float(r["measured_pg_m3"]),float(r["model_pg_m3"]))
               for r in csv.DictReader(f)}
    if corrected:
        with (ROOT/"captex17"/"short.csv").open(encoding="utf8") as f:
            ref = {(r["station"],r["start_utc"],int(r["hours"])): (float(r["measured_pg_m3"]),float(r[name]))
                   for r in csv.DictReader(f)}
        if old.keys() != ref.keys() or any(old[k][0] != ref[k][0] for k in old):
            raise ValueError("Corrected run must retain original measurements")
        old = ref
    additional, original = [], []
    for r in rows:
        key = (r["station"], r["start_utc"], r["hours"])
        if key in old:
            observed, estimate = old.pop(key)
            if r["measured_pg_m3"] != observed or r["model_pg_m3"] != estimate:
                raise ValueError("Changed original observation or estimate: "+str(key))
            original.append(r)
        else:
            additional.append(r)
    if old or not additional:
        raise ValueError("Incomplete split")
    return dict(original=stats(original), additional=stats(additional), full=stats(rows))


def run(ref, inputs, cache, work, proof, number):
    event = Release(number)
    work.mkdir(exist_ok=False, parents=True)
    proof.mkdir(exist_ok=False, parents=True)
    original = json.loads((ROOT/"captex6/receipt.json").read_text(encoding="utf8"))
    for name, digest in original["archive_sha256"].items():
        verified(cache/name, digest)
    stations, data, station = reports(cache, event)
    raw, hashes = grid(inputs, event)
    products = weather(raw, station)
    sites, obs = receivers(inputs, event)
    sondes, levels = upper(cache, work, event)
    _, terrain = c.geography(cache, work)
    controls(ref, work, stations, sondes, sites, terrain, event)

    def solve(case):
        folder = work/case
        folder.mkdir()
        for pattern in ("*.DAT","*.INP"):
            for path in work.glob(pattern):
                shutil.copyfile(path, folder/path.name)
        surf(folder, case, products[case], data, event)
        msg = execute(ref, folder, "calmet", "CMET", c.CALMET_SHA, event)
        bridge = native.arl.sha((folder/"CMET.DAT").read_bytes())
        log = execute(ref, folder, "calpuff", "CPUF", native.ENGINE_HASH, event)
        verified(folder/"CMET.DAT", bridge)
        field = concentrations(log, len(sites), event)
        rows = list(pairs(sites, obs, field, event))
        dst = proof/case
        dst.mkdir()
        native.write_csv(dst/"paired.csv", rows)
        c.archive_forcing(folder/"SURF.DAT", dst/"SURF.txt")
        audit = review(case, rows, corrected=True) if number == 1 else dict(full=stats(rows))
        files = {p.name.upper():native.arl.sha(p.read_bytes()) for p in sorted(folder.iterdir())
                 if p.suffix.lower() in {".dat", ".con", ".inp", ".exe"}}
        return dict(case=case, sha256=files, sections=audit,
                    warnings=[s.strip() for s in msg.splitlines() if "reset to " in s])

    with ThreadPoolExecutor(3) as pool:
        runs = list(pool.map(solve, c.CASES))
    for k in ("CMET.INP","CPUF.INP","GEO1KM.DAT", *(f"U{i}.DAT" for i in c.UPPER)):
        if len({r["sha256"][k] for r in runs}) != 1:
            raise ValueError(f"Control mismatch: {k}")
    for k in ("SURF.DAT","CMET.DAT","CPUF.CON"):
        if len({r["sha256"][k] for r in runs}) != 3:
            raise ValueError(f"Indistinguishable input or output: {k}")
    for ident in c.UPPER:
        c.archive_forcing(work/f"U{ident}.DAT", proof/f"U{ident}.txt")
    summary = dict(release=number, start_utc=str(event.start), end_utc=str(event.end),
                   source_kg=event.kg, surface=event.surface, met_hours=len(event.clock), hours=HOURS,
                   radiosonde_levels=sum(levels), observed_sha256=event.sha, policy_sha256=POLICY,
                   archive_sha256=original["archive_sha256"], awrf_sha256=hashes, runs=runs)
    (proof/"audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")
    for r in runs:
        print(r["case"],r["sections"])


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number", type=int, choices=(1,3))
    for label in ("ref","inputs","cache","work","proof"):
        cli.add_argument(label,type=Path)
    run(**vars(cli.parse_args()))
