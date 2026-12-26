"""Sudbury CAPTEX 5 and 7. Reuse the locked 3-way strategy on two unseen releases."""

import argparse
import csv
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np

if __package__:
    from . import captex8_native as prev
else:
    import captex8_native as prev


prior = prev.prior
HOUR = prior.HOUR
ROOT = prior.ROOT
met = prior.c
arl = prior.native.arl


class Release:
    def __init__(self, number):
        if number not in (5, 7):
            raise ValueError("Only Sudbury releases 5 and 7 are supported")
        self.number = number
        stamp, self.lat, self.lon, self.kg = arl.RELEASES[number]
        self.actual = datetime.strptime("1983"+stamp, "%Y%m%d%H%M")
        self.start = self.actual.replace(minute=0)
        self.end = self.start + 24*HOUR
        self.warmup = self.start.hour + 19
        self.clock = [self.start + i*HOUR for i in range(-self.warmup, 25)]
        self.surface = ("717300-99999",*met.SURFACE[1:])
        # Use one station network for the entire event, never mix soundings
        # from different sites under one identity.
        self.upper = ("72734","72520","72528")
        self.sondes = [self.clock[0].replace(hour=0) + i*12*HOUR for i in range(7)]
        with (ROOT/"captex.csv").open(encoding="utf8") as f:
            row = next(r for r in csv.DictReader(f) if int(r["release"]) == number)
        if (row["start_utc"] != self.actual.isoformat()+"Z" or int(row["duration_min"]) != 180
                or [float(row[k]) for k in ("lat","lon","mass_kg")] != [self.lat,self.lon,self.kg]):
            raise ValueError("Changed release time, location, duration or mass")
        self.sha = row["obs_sha256"]


def source(folder, event):
    control = folder/"CMET.INP"
    text = control.read_text(encoding="ascii")
    if text.count("UPDAT=U74570.DAT") != 1 or "! US1  ='U734'    72734 " not in text:
        raise ValueError("Station and profile file must be rebound together")
    control.write_text(text.replace("UPDAT=U74570.DAT","UPDAT=U72734.DAT"),encoding="ascii")
    prev.source(folder,event)
    control = folder/"CPUF.INP"
    text = met.edit(control.read_text(encoding="ascii"),dict(XLATIN=46.617,XLONIN=-80.800,ELEVIN=348))
    control.write_text(text,encoding="ascii")


def surface_row(row):
    """ISD station values. Use the documented SURF missing code for unknown sky or weather."""
    canada = row[4:15] == "71730099999"
    if (row[63]+row[69]+row[92]+row[98] != ("1111" if canada else "5555")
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
    if sky and sky[0] in {"GF199009","GF199999"}:
        cover = 9999
    elif sky and sky[2] in "15" and int(sky[1]) <= 8:
        cover = round(10*int(sky[1])/8)
    else:
        raise ValueError("Unresolved cloud cover")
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
    if not wx <= {0,1,2,3,5,10,11,15,17,20,21,25,26,44,45,51,60,61,68,80,81,85,95}:
        raise ValueError("Unexpected weather")
    if wx & {68,85}:
        # No wet deposition. Retain the missing code for frozen/mixed weather.
        precip = 9999
    elif wx & {51,60,61,80,81} or (gauge and 0 < int(gauge[1]) < 9999):
        precip = 1
    elif wx or (gauge and int(gauge[1]) == 0):
        precip = 0
    else:
        precip = 9999
    return f"{speed:.3f} {wind:.1f} {ceiling} {cover} {t+273.15:.3f} {humidity} {p:.3f} {precip}"


def reports(cache, event, extra):
    wanted = [d.strftime("%Y%m%d%H%M") for d in event.clock]
    sites, data, exceptions = [], [], []
    for code in event.surface:
        with gzip.open((extra if code == event.surface[0] else cache)/f"{code}-1983.gz","rt",encoding="ascii") as f:
            rows = [r for r in f if r[15:27] in wanted]
        if ([r[15:27] for r in rows] != wanted or len({r[28:41] for r in rows}) != 1
                or any(r[4:15] != code.replace("-","") for r in rows)):
            raise ValueError("Missing, duplicate or displaced ISD observation")
        r = rows[0]
        sites.append(met.coords(r[51:54],int(code[:5]),int(r[34:41])/1000,int(r[28:34])/1000))
        if code == event.surface[0]:
            if any(v[28:41]!="+46617-080800" or v[46:54]!="+0348YSB" for v in rows):
                raise ValueError("Sudbury coordinates changed")
            aux = []
            for v in rows[-25:]:
                speed,angle,_,_,kelvin,*_ = map(float,surface_row(v).split())
                radians = math.radians(angle)
                aux.append([-speed*math.sin(radians),-speed*math.cos(radians),kelvin])
            aux = np.array(aux)
        data.append([surface_row(v) for v in rows])
        for stamp, row in zip(wanted, data[-1]):
            fields = row.split()
            if fields[-1] != "0" or fields[3] == "9999":
                exceptions.append(dict(site=code,utc=stamp,sky=int(fields[3]),precip=int(fields[-1])))
    return sites, data, aux, exceptions


def grid(inputs, event):
    lon, lat, gamma = prior.native.upper.grid()
    dist = np.hypot((lon+80.800)*np.cos(np.deg2rad(46.617)), lat-46.617)
    j = np.unravel_index(np.argmin(dist), dist.shape)
    cos, sin = np.cos(gamma[j]), np.sin(gamma[j])
    result, hashes = [], {}
    with (ROOT/"captex_surface.csv").open(encoding="utf8") as f:
        proof = {r["time_utc"]: r["sha256"] for r in csv.DictReader(f) if int(r["release"]) == event.number}
    directory = inputs/f"headers{event.number}"
    first, _, _ = prior.native.arl.parse_header((directory/"000.dat").read_bytes())
    for i in range(prior.HOURS+1):
        instant = event.start+i*HOUR
        key = instant.isoformat()+"Z"
        name = f"{(instant-first)//HOUR:03d}.dat"
        header = (directory/name).read_bytes()
        if prior.native.arl.parse_header(header)[0] != instant:
            raise ValueError("Displaced ARL hour")
        raw = prior.verified(inputs/f"surface{event.number}"/name, proof[key])
        hashes[key] = proof[key]
        s = prior.native.surface.unpack(raw, header)
        u, v = s["U10M"][j], s["V10M"][j]
        result.append([u*cos+v*sin, v*cos-u*sin, s["T02M"][j]])
    data = np.asarray(result)
    if not np.isfinite(data).all() or not ((200 < data[:, 2]) & (data[:, 2] < 330)).all():
        raise ValueError("Invalid grid field")
    if dist[j]*111.2 > 10:
        raise ValueError("Grid does not cover Sudbury")
    return data, hashes, dict(lat=float(lat[j]),lon=float(lon[j]),distance_km=float(dist[j]*111.2),
                              row=int(j[0]),col=int(j[1]))


def run(number, ref, inputs, cache, work, proof, extra):
    event = Release(number)
    work.mkdir(parents=True, exist_ok=False)
    original = json.loads((ROOT/"captex6/receipt.json").read_bytes())
    hashes_in = original["archive_sha256"]
    del hashes_in["USM00074570-data.txt.zip"], hashes_in["745700-13840-1983.gz"]
    new = {"USM00072734-data.txt.zip":"d3e948caccf5664842fb8a2dae305f5b660a8d0ee5773e30ad5070b4f7b640a6",
           "717300-99999-1983.gz":"8cafc7f5881383981500a6562fc36d443c9ea878af8bda141d3fa64a7e744776"}
    for name, digest in new.items():
        prior.verified(extra/name,digest)
    for name, digest in original["archive_sha256"].items():
        prior.verified(cache/name, digest)
    stations, data, aux, exceptions = reports(cache, event, extra)
    raw, hashes, cell = grid(inputs, event)
    products = prior.weather(raw, aux)
    sites, obs = prior.receivers(inputs, event)
    if not obs or min(t for _,t,_ in obs) < event.actual:
        raise ValueError("No complete post-release windows")
    for code in event.upper:
        name = f"USM000{code}-data.txt.zip"
        shutil.copyfile((extra if code=="72734" else cache)/name,work/name)
    sondes, levels = prev.upper(work, work, event, None)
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
        if not re.search(r"YSB\s+71730\s+249\.6\s+760\.7\s+46\.617\s+80\.800",message):
            raise ValueError("Sudbury site missing from CALMET")
        bridge = arl.sha((folder/"CMET.DAT").read_bytes())
        log = prior.execute(ref, folder,"calpuff","CPUF",prior.native.ENGINE_HASH,event)
        if f"! SRCNAM = CAPTEX{number} ! ! X = 251.14924,761.04612," not in log:
            raise ValueError("Incorrect volume source in CALPUFF")
        kilograms = prev.check_source(log, event)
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
                   actual_release_utc=str(event.actual),source_kg=event.kg,hour_factors=prev.hourly_fraction(event).tolist(),
                   upper=event.upper,new_sources=new,sudbury_grid=cell,
                   surface=event.surface,met_hours=len(event.clock),hours=24,surface_flags=exceptions,
                   sounding_utc=list(map(str,event.sondes)),radiosonde_levels=sum(levels),
                   observed_sha256=event.sha,policy_sha256=prior.POLICY,archive_sha256=original["archive_sha256"],
                   awrf_sha256=hashes,runs=runs)
    (proof/"audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")


def timing(root):
    """Apply the existing common-detection timing metric; never collapse missing peaks to zero."""
    import pandas as pd
    if __package__:
        from . import captex8_timing as peaks
    else:
        import captex8_timing as peaks
    rows, records = [], []
    for number in (5,7):
        event = None
        for key in peaks.ARMS:
            frame = pd.read_csv(root/f"release{number}"/key/"paired.csv").sort_values(peaks.KEY).reset_index(drop=True)
            if frame.duplicated(peaks.KEY).any():
                raise ValueError("Duplicate sample window")
            if event is None:
                event = frame[peaks.KEY+["measured_pg_m3"]].copy()
            else:
                pd.testing.assert_frame_equal(event[peaks.KEY+["measured_pg_m3"]],
                                              frame[peaks.KEY+["measured_pg_m3"]],check_exact=True)
            event[key] = frame.model_pg_m3
        event["start_utc"] = pd.to_datetime(event.start_utc,utc=True)
        event["observed"] = event.measured_pg_m3
        group = pd.DataFrame([dict(release=number,station=s,**peaks.timing(g))
                              for s,g in event.groupby("station")])
        records.append(group)
        eligible = group[group.eligible]
        for key in peaks.ARMS:
            rows.append(dict(release=number,arm=key,eligible=len(eligible),common=eligible.common.sum(),
                             missed=(eligible[key+"_peak"]==0).sum(),
                             peak_mae=eligible[key+"_error"].mean(),
                             time_mae_hours=eligible[key+"_time_error"].mean()))
    return pd.concat(records,ignore_index=True),pd.DataFrame(rows)


def save_timing(root):
    detail,summary = timing(root)
    detail.to_csv(root/"timing.csv",index=False,lineterminator="\n")
    summary.to_csv(root/"peaks.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number", type=int, choices=(5,7))
    for argument in ("ref","inputs","cache","work","proof","extra"):
        cli.add_argument(argument, type=Path)
    run(**vars(cli.parse_args()))
