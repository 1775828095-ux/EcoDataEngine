"""Dayton CAPTEX 2 and 4. Reuse the locked 3-way strategy on two unseen releases."""

import argparse
import csv
from datetime import datetime
from zipfile import ZipFile
import gzip
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np

if __package__:
    from . import captex7_native as prior
else:
    import captex7_native as prior


HOUR = prior.HOUR
ROOT = prior.ROOT
met = prior.c
arl = prior.native.arl


class Release:
    def __init__(self, number):
        if number not in (2, 4):
            raise ValueError("Only Dayton releases 2 and 4 are supported")
        self.number = number
        stamp, self.lat, self.lon, self.kg = arl.RELEASES[number]
        self.actual = datetime.strptime("1983"+stamp, "%Y%m%d%H%M")
        self.start = self.actual.replace(minute=0)
        self.end = self.start + 24*HOUR
        self.warmup = self.start.hour - 5
        self.clock = [self.start + i*HOUR for i in range(-self.warmup, 25)]
        self.surface = met.SURFACE
        # Use one station network for the entire event, never mix soundings
        # from different sites under one identity.
        self.upper = ("72425","72520","72528") if number == 4 else met.UPPER
        self.sondes = [self.start.replace(hour=0) + i*12*HOUR for i in range(5)]
        with (ROOT/"captex.csv").open(encoding="utf8") as f:
            row = next(r for r in csv.DictReader(f) if int(r["release"]) == number)
        if (row["start_utc"] != self.actual.isoformat()+"Z" or int(row["duration_min"]) != 180
                or [float(row[k]) for k in ("lat","lon","mass_kg")] != [self.lat,self.lon,self.kg]):
            raise ValueError("Changed release time, location, duration or mass")
        self.sha = row["obs_sha256"]


def hourly_fraction(event):
    """Convert constant mass rate into UTC hour averages without rounding off its start."""
    start = event.actual
    stop = start + 3*HOUR
    factors = np.zeros(24)
    for h in range(24):
        at = event.start + h*HOUR
        factors[at.hour] = max(0., (min(stop,at+HOUR)-max(start,at))/HOUR)
    if event.end-event.start != 24*HOUR or not np.isclose(factors.sum(),3):
        raise ValueError("Incomplete or repeated emission")
    return factors


def source(folder, event):
    if event.number == 4:
        control = folder/"CMET.INP"
        text = control.read_text(encoding="ascii")
        if text.count("UPDAT=U74570.DAT") != 1 or "! US1  ='U425'    72425 " not in text:
            raise ValueError("Station and profile file must be rebound together")
        control.write_text(text.replace("UPDAT=U74570.DAT","UPDAT=U72425.DAT"),encoding="ascii")
    path = folder/"CPUF.INP"
    raw = path.read_text(encoding="ascii")
    name = f"! SRCNAM = CAPTEX{event.number} ! ! IVARY = 1 ! ! PMCH = "
    values = ",".join(f"{x:.10g}" for x in hourly_fraction(event))
    edited, changed = re.subn(re.escape(name)+r"[01,]+ ! !END!", name+values+" ! !END!", raw)
    if changed != 1 or "! MWET = 0 !" not in raw or "! MDRY = 0 !" not in raw:
        raise ValueError("Unexpected source profile or deposition settings")
    path.write_text(edited, encoding="ascii")


def check_source(log, event):
    match = re.search(rf"volume source:\s+CAPTEX{event.number}\s+number:\s+1\s+qvl1\s*=\s*([\d.]+)"
                      r"\s+emission factors for species: PMCH\s+IVARY\s*=\s*1\s+((?:[\d.]+\s+){24})", log)
    if not match:
        raise ValueError("Missing solver emission summary")
    factors = np.fromstring(match[2], sep=" ")
    # Output control listing is rounded to three decimal places.
    if not np.allclose(factors, hourly_fraction(event), atol=.0005, rtol=0):
        raise ValueError("Solver applied a different hour profile")
    kg = float(match[1])*factors.sum()*3.6
    if abs(kg-event.kg) > .001:
        raise ValueError("Solver emission mass differs from report")
    return float(kg)


def surface_row(row):
    """ISD station values. Use the documented SURF missing code for unknown sky or weather."""
    ffo = row[4:15] == "74570013840"
    if (row[63]+row[69]+row[92]+row[98] != ("1111" if ffo else "5555")
            or row[75] not in "145"):
        raise ValueError("Unverified station quality")
    wind, speed = int(row[60:63]), int(row[65:69])/10
    if wind == 999 and row[64] in "C9" and speed == 0:
        wind = 0
    elif row[64] != "N":
        raise ValueError("Unknown wind type")
    t, dew = int(row[87:92])/10, int(row[93:98])/10
    ceiling = int(row[70:75])
    ceiling = 999 if ceiling == 22000 else round(ceiling/30.48)
    sky = re.search(r"GF1(\d\d)\d\d(\d)", row)
    if row[4:27] == "72528014733198310150600" and sky and sky[0]=="GF199009":
        cover = 9999
    elif sky and sky[2] in "15" and int(sky[1]) <= 8:
        cover = round(10*int(sky[1])/8)
    else:
        raise ValueError("Unresolved cloud cover")
    if ffo:
        if row[104] != "1" or int(row[46:51]) != 251:
            raise ValueError("FFO sea-level pressure or altitude changed")
        p = int(row[99:104])/10 * math.exp(-9.81*251/(287.05*(t+273.15+.00325*251)))
    else:
        ma = re.search(r"MA1\d{6}(\d{5})[15]", row)
        if not ma:
            raise ValueError("Missing station pressure")
        p = int(ma[1])/10
    if not (0 <= wind <= 360 and 0 <= speed < 80 and 0 <= ceiling <= 999
            and -80 < dew <= t < 60 and 800 <= p <= 1060):
        raise ValueError("Invalid surface observations")
    humidity = round(100*math.exp(17.67*dew/(dew+243.5)-17.67*t/(t+243.5)))
    # SURF IPCODE is a type, not the amount. A report of rain takes precedence
    # over a rounded zero gauge value. PMCH deposition is disabled in all arms.
    wx = {int(v) for v in re.findall(r"MW[1-9](\d\d)[15]",row)}
    gauge = re.search(r"AA[1-4]01(\d{4})\d[15]",row)
    if not wx <= {0,1,2,3,5,10,11,15,17,21,25,44,45,61,80,81,95}:
        raise ValueError("Unexpected weather")
    if wx & {61,80,81} or (gauge and 0 < int(gauge[1]) < 9999):
        precip = 1
    elif wx or (gauge and int(gauge[1]) == 0):
        precip = 0
    else:
        precip = 9999
    return f"{speed:.3f} {wind:.1f} {ceiling} {cover} {t+273.15:.3f} {humidity} {p:.3f} {precip}"


def reports(cache, event):
    wanted = [d.strftime("%Y%m%d%H%M") for d in event.clock]
    sites, data, exceptions = [], [], []
    for code in event.surface:
        with gzip.open(cache/f"{code}-1983.gz","rt",encoding="ascii") as f:
            rows = [r for r in f if r[15:27] in wanted]
        if ([r[15:27] for r in rows] != wanted or len({r[28:41] for r in rows}) != 1
                or any(r[4:15] != code.replace("-","") for r in rows)):
            raise ValueError("Missing, duplicate or displaced ISD observation")
        r = rows[0]
        sites.append(met.coords(r[51:54],int(code[:5]),int(r[34:41])/1000,int(r[28:34])/1000))
        if code == event.surface[0]:
            aux = np.array([prior.fixed.decode_record(v) for v in rows[-25:]])
        data.append([surface_row(v) for v in rows])
        for stamp, row in zip(wanted, data[-1]):
            fields = row.split()
            if fields[-1] != "0" or fields[3] == "9999":
                exceptions.append(dict(site=code,utc=stamp,sky=int(fields[3]),precip=int(fields[-1])))
    return sites, data, aux, exceptions


# NOAA's full history archive is updated. Verify the five actual sounding
# records (header and *all* levels) instead of pinning the current ZIP size.
RECORDS = (
    "7eb336d11fa3e0f4b6efa0f039148258e629077d472ed8afaee23350b7e33605",
    "2800fd02bd69529f88972f093e3747bc24b9bde5c214c17c44e12f9f897074d2",
    "846ecfc3807c2d16ca604b046d2300e6f3f817ef1e172fa0130fa437fc322417",
    "ba2f338ad37500377bc0d2db8c4f95594b51f9317a6bccfe19fa709bbc165ecb",
    "559e51921e16da69dc2aec7d9c1ab8bcee1e3897c857c87c8270dfdba908c850",
)


def upper(cache, work, event, supplemental):
    if event.number == 2:
        return prior.upper(cache, work, event)
    sites, counts = [], []
    dates = [stamp.strftime("%Y %m %d %H").encode() for stamp in event.sondes]
    for code in event.upper:
        path = (supplemental if code == "72425" else cache)/f"USM000{code}-data.txt.zip"
        text = ["UP.DAT          2.0             IGRA daily 00/12 UTC", "   1",
                "NOAA NCEI IGRA geopotential height, K, direction from true north, m/s", "NONE    ",
                f"  {event.sondes[0]:%Y  %j}    0 {event.sondes[-1]:%Y  %j}    0 500.    2    2",
                "     F    F    F    F"]
        stamps, coords = [], set()
        with ZipFile(path) as z, z.open(f"USM000{code}-data.txt") as stream:
            for head in stream:
                if not head.startswith(b"#"):
                    continue
                if head[13:26] > dates[-1]:
                    break
                if head[13:26] not in dates:
                    continue
                day = dates.index(head[13:26])
                rows = [stream.readline() for _ in range(int(head[32:36]))]
                if head[7:12] != code.encode() or day != len(stamps):
                    raise ValueError("Displaced station or duplicate sounding")
                if code == "72425" and arl.sha(head+b"".join(rows)) != RECORDS[day]:
                    raise ValueError("Source profile changed")
                coords.add((int(head[55:62])/10000,int(head[63:71])/10000))
                stamp = event.sondes[day]
                stamps.append(stamp)
                levels = []
                for row in rows:
                    p,h,t,wd,ws = [int(row[i:j]) for i,j in
                                   ((9,15),(16,21),(22,27),(40,45),(46,51))]
                    if min(p,h,wd,ws)<0 or t < -1000:
                        continue
                    if wd>360 or (levels and (p>=levels[-1][0] or h<=levels[-1][1])):
                        raise ValueError("Bad sounding level")
                    levels.append((p,h,t,wd,ws))
                    if p <= 50000:
                        break
                if not levels or levels[0][0]<90000 or levels[-1][0]>50000:
                    raise ValueError("Incomplete wind and temperature sounding")
                counts.append(len(levels))
                text.append(f"   6201  {int(code):8d}   {stamp.year:4d}{stamp.month:2d}{stamp.day:2d}{stamp.hour:2d}{'':35s}{len(levels):5d}")
                text.extend(f"{p/100:.2f},{h},{t/10+273.15:.2f},{wd},{ws/10:.2f}" for p,h,t,wd,ws in levels)
        if stamps != event.sondes or len(coords)!=1:
            raise ValueError("Displaced or missing sounding")
        lat,lon = coords.pop()
        sites.append(met.coords("U"+code[-3:],int(code),lon,lat))
        (work/f"U{code}.DAT").write_text("\n".join(text)+"\n",encoding="ascii")
    return sites, counts


def run(number, ref, inputs, cache, work, proof, supplemental=None):
    event = Release(number)
    work.mkdir(parents=True, exist_ok=False)
    original = json.loads((ROOT/"captex6/receipt.json").read_bytes())
    if number == 4:
        del original["archive_sha256"]["USM00074570-data.txt.zip"]
    for name, digest in original["archive_sha256"].items():
        prior.verified(cache/name, digest)
    stations, data, aux, exceptions = reports(cache, event)
    raw, hashes = prior.grid(inputs, event)
    products = prior.weather(raw, aux)
    sites, obs = prior.receivers(inputs, event)
    if not obs or min(t for _,t,_ in obs) < event.actual:
        raise ValueError("No complete post-release windows")
    sondes, levels = upper(cache, work, event, supplemental or cache)
    _, terrain = met.geography(cache, work)
    prior.controls(ref, work, stations, sondes, sites, terrain, event)
    source(work, event)
    runs = []
    for name in met.CASES:
        folder = work/name
        folder.mkdir()
        for pattern in ("*.DAT","*.INP"):
            for path in work.glob(pattern):
                shutil.copyfile(path, folder/path.name)
        prior.surf(folder,name,products[name],data,event)
        message = prior.execute(ref, folder,"calmet","CMET",met.CALMET_SHA,event)
        for idx, ident in enumerate(event.upper,1):
            if not (re.search(rf"\bUP{idx}\.DAT\s+{29+idx}\s+u{ident}\.dat\b",message)
                    and re.search(rf"\bU{ident[-3:]}\s+{ident}\s+",message)):
                raise ValueError("Incorrect upper station in solver log")
        bridge = arl.sha((folder/"CMET.DAT").read_bytes())
        log = prior.execute(ref, folder,"calpuff","CPUF",prior.native.ENGINE_HASH,event)
        kilograms = check_source(log, event)
        prior.verified(folder/"CMET.DAT",bridge)
        hits = prior.concentrations(log,len(sites),event)
        rows = list(prior.pairs(sites,obs,hits,event))
        files = {p.name.upper():arl.sha(p.read_bytes()) for p in sorted(folder.iterdir())
                 if p.suffix.lower() in {".dat",".con",".inp",".exe"}}
        runs.append(dict(case=name,sha256=files,solver_kg=kilograms,metrics=prior.stats(rows),
                         warnings=[s.strip() for s in message.splitlines() if "reset to " in s],rows=rows))
        print(number,name,runs[-1]["metrics"],flush=True)
    for key in ("CMET.INP","CPUF.INP","GEO1KM.DAT",*(f"U{code}.DAT" for code in event.upper)):
        if len({r["sha256"][key] for r in runs}) != 1:
            raise ValueError(f"Control drift for {key}")
    for key in ("SURF.DAT","CMET.DAT","CPUF.CON"):
        if len({r["sha256"][key] for r in runs}) != 3:
            raise ValueError(f"Unchanged field or output for {key}")
    proof.mkdir(parents=True,exist_ok=False)
    for r in runs:
        directory = proof/r["case"]
        directory.mkdir()
        prior.native.write_csv(directory/"paired.csv",r.pop("rows"))
        met.archive_forcing(work/r["case"]/"SURF.DAT",directory/"SURF.txt")
    for code in event.upper:
        met.archive_forcing(work/f"U{code}.DAT",proof/f"U{code}.txt")
    summary = dict(release=number,start_utc=str(event.start),end_utc=str(event.end),
                   actual_release_utc=str(event.actual),source_kg=event.kg,hour_factors=hourly_fraction(event).tolist(),
                   upper=event.upper,profile_sha256=RECORDS if number==4 else None,
                   surface=event.surface,met_hours=len(event.clock),hours=24,surface_flags=exceptions,
                   sounding_utc=list(map(str,event.sondes)),radiosonde_levels=sum(levels),
                   observed_sha256=event.sha,policy_sha256=prior.POLICY,archive_sha256=original["archive_sha256"],
                   awrf_sha256=hashes,runs=runs)
    (proof/"audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number", type=int, choices=(2,4))
    for argument in ("ref","inputs","cache","work","proof"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--supplemental",type=Path,help="Folder containing USM00072425-data.txt.zip for release 4")
    run(**vars(cli.parse_args()))
