"""Re-run CAPTEX with opaque sky fractions and a zero-emission restart for hours 25–48."""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

if __package__:
    from . import captex8_expand as north
else:
    import captex8_expand as north

mid, old, met = north.prev, north.prior, north.met
ROOT, HOUR = north.ROOT, north.HOUR
RELEASES = (1, 2, 3, 4, 5, 7)
NORTH = {"USM00072734-data.txt.zip": "d3e948caccf5664842fb8a2dae305f5b660a8d0ee5773e30ad5070b4f7b640a6",
         "717300-99999-1983.gz": "8cafc7f5881383981500a6562fc36d443c9ea878af8bda141d3fa64a7e744776"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original(number):
    stem = "captex7" if number in (1, 3) else "captex8" if number in (2, 4) else "captex8expand"
    return ROOT / stem / f"release{number}"


def periods(number):
    part = old if number in (1, 3) else mid if number in (2, 4) else north
    day = part.Release(number)
    day.actual = getattr(day, "actual", day.start)
    day.upper = getattr(day, "upper", met.UPPER)
    nxt = copy(day)
    nxt.start = day.end
    nxt.end = day.end + 24*HOUR
    nxt.clock = [nxt.start + i*HOUR for i in range(25)]
    nxt.warmup = 0
    both = copy(day)
    both.end = nxt.end
    both.clock = day.clock + nxt.clock[1:]
    both.sondes = day.sondes + [day.sondes[-1]+i*HOUR for i in (12, 24)]
    return day, nxt, both


def weather(number, cache, archive, extra, day, nxt):
    def get(period):
        if number > 4:
            return north.reports(cache, period, extra)[:3]
        if number in (1, 3) and period is day:
            return old.reports(cache, period)
        return mid.reports(cache, period)[:3]

    sites, data, aux = get(day)
    more_sites, more, obs = get(nxt)
    if sites != more_sites or not np.array_equal(aux[-1], obs[0]):
        raise ValueError("Meteorological site or observation changed at restart")
    data = [a+b[1:] for a,b in zip(data, more, strict=True)]
    fetch = north.grid if number > 4 else old.grid
    raw, pins = fetch(archive, day)[:2]
    grid, pins2 = fetch(archive, nxt)[:2]
    if not np.array_equal(grid[0], raw[-1]) or len(pins | pins2) != 49:
        raise ValueError("Displaced grid hour")
    first, second = old.weather(raw, aux), old.weather(grid, obs)
    return sites, data, {k:np.vstack([v,second[k][1:]]) for k,v in first.items()}, pins | pins2


def forcing_inputs(cache, archive, extra, supplemental, dest, day, nxt, both):
    number = day.number
    prior = json.loads((ROOT / "captex6/receipt.json").read_bytes())
    expected = prior["archive_sha256"]
    if number in (4, 5, 7):
        del expected["USM00074570-data.txt.zip"]
    if number > 4:
        del expected["745700-13840-1983.gz"]
        expected.update(NORTH)
    for name, pin in expected.items():
        source = (extra if name in NORTH else cache)/name
        if sha(source) != pin:
            raise ValueError("Unexpected archive: " + name)
        if name.startswith("USM"):
            shutil.copyfile(source, dest/name)
    if number == 4:
        # The reader authenticates each of the seven 72425 sounding records.
        src = supplemental/"USM00072425-data.txt.zip"
        expected[src.name] = sha(src)
    sondes, levels = mid.upper(dest, dest, both, supplemental)
    if len(levels) != len(day.upper)*len(both.sondes):
        raise ValueError("Incomplete vertical profiles")
    sites, data, products, keys = weather(number, cache, archive, extra, day, nxt)
    _, terrain = met.geography(cache, dest)
    return sites, data, products, sondes, terrain, dict(inputs=expected, awrf=keys, levels=levels)


def restart_control(text, next_day):
    """Switch the write-only run to a read-only restart with zero PMCH release."""
    if "! MRESTART" not in text or not re.search(r"! IRLG\s*=\s*24\s*!", text):
        raise ValueError("Unexpected restart template")
    if next_day is None:
        text = met.edit(text, dict(MRESTART=2, NRESPD=24))
        text, n = re.subn(r"\* RSTARTE= +\*", "! RSTARTE = CONT.DAT !", text)
    else:
        start = next_day.start
        text = met.edit(text, dict(MRESTART=1, IBMO=start.month, IBDY=start.day, IBHR=start.hour+1))
        text, n = re.subn(r"\* RSTARTB= +\*", "! RSTARTB = CONT.DAT !", text)
        src = rf"(! SRCNAM = CAPTEX{next_day.number} ! ! X = [^!\n]*,)[0-9.]+ !"
        text, count = re.subn(src, lambda m:m[1]+"0.0 !", text)
        values = ",".join(["0"]*24)
        text, profile = re.subn(r"(! IVARY = 1 ! ! PMCH = )[\d.,]+ !", lambda m:m[1]+values+" !", text)
        if count != 1 or profile != 1:
            raise ValueError("Failed to isolate second-day emissions")
    if n != 1:
        raise ValueError("Missing or ambiguous restart binding")
    return text


def check_restart(log, day, *, hours=24):
    if hours not in (12, 24) or day.end-day.start != hours*HOUR:
        raise ValueError("Incomplete day")
    rate = re.findall(rf"volume source:\s+CAPTEX{day.number}\s+number:\s+1\s+qvl1\s*=\s*([.\dEe+\-]+)",log)
    if (len(rate) != 1 or float(rate[0]) != 0 or not re.search(r"RESTARTB\.DAT\s+3\s+CONT\.DAT", log)
            or not re.search(r"mrestart=\s+1\b",log) or "! PMCH = "+",".join(["0"]*24)+" !" not in log):
        raise ValueError("Nonzero source or unverified restart readback")


def check_sky(path, number, name):
    saved = (original(number)/name/"SURF.txt").read_text("ascii").splitlines()
    current = path.read_text("ascii").splitlines()
    diffs, missing = 0, 0
    for i, (a, b) in enumerate(zip(saved, current[:len(saved)], strict=True)):
        old_row, new_row = a.split(), b.split()
        if i == 4:
            if old_row[:3]+old_row[6:] != new_row[:3]+new_row[6:]:
                raise ValueError("Unexpected meteorology start or sites")
            continue
        if i >= 10 and (i-10) % 6 and len(old_row) == len(new_row) == 8:
            diffs += new_row[3] != old_row[3]
            missing += new_row[3] == "9999"
            old_row[3] = new_row[3]
        if old_row != new_row:
            raise ValueError(f"First-day field drift for {number}/{name}, line {i+1}")
    return dict(changed_icc=diffs, missing_icc=missing, original_rows=(len(saved)-10)//6*5)


def concentration_rows(sites, obs, fields, day, nxt):
    if (nxt.start != day.end or day.end-day.start != 24*HOUR or nxt.end-nxt.start != 24*HOUR
            or fields.shape != (48,len(sites)) or not np.isfinite(fields).all() or np.any(fields < 0)):
        raise ValueError("Invalid two-day field dimensions")
    labels = {site:i for i,site in enumerate(sites)}
    for (site, stamp, hours), value in sorted(obs.items()):
        offset, rest = divmod(stamp-day.start, HOUR)
        if (site not in labels or not (0 <= value < float("inf")) or rest or stamp < day.actual
                or hours not in (3, 6) or not (0 <= offset <= 48-hours)):
            raise ValueError("Invalid measurement window")
        period = "first" if offset+hours <= 24 else "second" if offset >= 24 else "crossing"
        yield dict(station=site, start_utc=stamp.isoformat()+"Z", hours=hours, measured_pg_m3=value,
                   model_pg_m3=float(fields[offset:offset+hours, labels[site]].mean()), period=period)


def solve(ref, work, day, nxt, both, sites, observed, name, product, records):
    first, second = work/name/"first", work/name/"second"
    first.mkdir(parents=True)
    second.mkdir()
    for ext in ("*.DAT","*.INP"):
        for file in work.glob(ext):
            shutil.copyfile(file, first/file.name)
    old.surf(first,name,product,records,both)
    sky = check_sky(first/"SURF.DAT", day.number, name)
    cmet = old.execute(ref, first, "calmet", "CMET", met.CALMET_SHA, both)
    for idx, code in enumerate(day.upper,1):
        if (not re.search(rf"\bUP{idx}\.DAT\s+{29+idx}\s+u{code}\.dat\b",cmet)
                or not re.search(rf"\bU{code[-3:]}\s+{code}\s+",cmet)):
            raise ValueError("Mismatched upper-air site")
    forcing = sha(first/"CMET.DAT")
    ctrl = (work/"CPUF.INP").read_text("ascii")
    (first/"CPUF.INP").write_text(restart_control(ctrl,None), encoding="ascii")
    one = old.execute(ref,first,"calpuff","CPUF",old.native.ENGINE_HASH,day)
    kg = mid.check_source(one,day)
    if (f"Restart file written at period:  {day.end:%Y%j%H}" not in one
            or (first/"CONT.DAT").stat().st_size == 0):
        raise ValueError("Unverified restart timestamp")
    restart = sha(first/"CONT.DAT")
    for file in ("CONT.DAT","CMET.DAT"):
        shutil.copyfile(first/file,second/file)
    (second/"CPUF.INP").write_text(restart_control(ctrl,nxt),encoding="ascii")
    two = old.execute(ref,second,"calpuff","CPUF",old.native.ENGINE_HASH,nxt)
    check_restart(two,nxt)
    if sha(first/"CMET.DAT") != forcing or sha(second/"CMET.DAT") != forcing or sha(second/"CONT.DAT") != restart:
        raise ValueError("Unmatched forcing or restart")
    field = np.vstack([old.concentrations(one,len(sites),day), old.concentrations(two,len(sites),nxt)])
    rows = list(concentration_rows(sites, observed, field, day,nxt))
    digest = {str(p.relative_to(work/name).as_posix()):sha(p) for folder in (first,second)
              for p in sorted(folder.iterdir()) if p.suffix.lower() in {".dat",".con",".inp",".exe",".lst"}}
    return rows,dict(name=name, release_kg=kg, restart_kg=0, met_sha256=forcing, restart_sha256=restart,
                     sha256=digest, sky=sky, warnings=[r.strip() for r in cmet.splitlines() if "reset to " in r])


def run(number, ref, archive, cache, extra, supplemental, work, proof):
    day, nxt, both = periods(number)
    work.mkdir(parents=True,exist_ok=False)
    sites, observed = old.receivers(archive, both)
    stations, data, weather_inputs, sondes, terrain, receipt = forcing_inputs(
        cache,archive,extra,supplemental,work,day,nxt,both)
    # Meteorology spans the full 48 h. Each concentration call remains exactly 24 h.
    cfg = copy(day)
    cfg.clock = both.clock
    old.controls(ref, work, stations, sondes, sites, terrain, cfg)
    if number > 4:
        north.source(work, day)
    elif number in (2,4):
        mid.source(work, day)
    results = {}
    for name in met.CASES:
        results[name] = solve(ref,work,day,nxt,both,sites,observed,name,weather_inputs[name],data)
    if len({e[1]["met_sha256"] for e in results.values()}) != 3:
        raise ValueError("No distinct meteorological inputs")
    proof.mkdir(parents=True,exist_ok=False)
    for name,(rows,_) in results.items():
        old.native.write_csv(proof/f"{name}.csv",rows)
    receipt.update(release=number, starts=day.actual.isoformat()+"Z", end=both.end.isoformat()+"Z",
                   nominal_kg=day.kg, observations=day.sha, policy=old.POLICY, sites=sites,
                   upper=day.upper, surface=day.surface, hours=48, runs=[r[1] for r in results.values()])
    (proof/"receipt.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    print(number,len(observed),results["grid"][1]["sky"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number",type=int,choices=RELEASES)
    for key in ("ref","archive","cache","extra","supplemental","work","proof"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
