"""CAPTEX-1 source-column diagnostic using NOAA AWRF and CALPUFF 5.8.5 ISC mode."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from pyproj import Proj

if __package__:
    from . import captex_inputs as arl, captex_surface as surface, captex_upper as upper
else:
    import captex_inputs as arl
    import captex_surface as surface
    import captex_upper as upper


START = datetime(1983, 9, 18, 17)
END = datetime(1983, 9, 19, 6)
HOURS = int((END - START) / arl.HOUR)
PROJ = Proj("+proj=lcc +lat_0=39.8 +lon_0=-84.05 +lat_1=35 +lat_2=45 +datum=WGS84")
ENGINE_HASH = "7e9d402def235a73416b93435f3f8908e840f159a22f2f93409a5e404cd31aac"
CONTROL_HASH = "169ee5378e9b06897c32d2359aec6abc1961a4262af1849096ffc9a8952e10a0"


def acquire(folder, cache, hour):
    index = (folder / "headers1" / f"{hour:03d}.dat").read_bytes()
    stamp, stride, (_, levels) = arl.parse_header(index)
    size = surface.RECORD * (1 + sum(len(row[1]) for row in levels[:11]))
    target = cache / f"{hour:03d}.arl"
    if not target.exists():
        import requests
        with requests.Session() as session:
            data, total = arl.request(session, arl.MET.format(1), stride * hour, size)
        if total != 96 * stride or not data.startswith(index):
            raise ValueError("Archive or timestamp changed")
        target.write_bytes(data)
    data = target.read_bytes()
    if len(data) != size or not data.startswith(index) or stamp != START + arl.HOUR * (hour - 10):
        raise ValueError("Incomplete or shifted meteorology")
    return data


def unpack(raw):
    header = raw[:arl.INDEX]
    _, _, (_, levels) = arl.parse_header(header)
    index, offset = 158, surface.RECORD
    for layer, (eta, fields) in enumerate(levels[:11]):
        vals = {}
        index += 8
        for name in fields:
            label = header[:10] + f"{layer:2d}".encode() + header[12:14] + name.encode()
            vals[name] = surface.decode(raw[offset:offset+surface.RECORD], label, int(header[index+4:index+7]))
            index += 8
            offset += surface.RECORD
        yield float(eta), vals


def srdt(speed, solar):
    # MMIF 4.1 Table 2-2. Reject conditions requiring night lapse-rate information.
    if not (math.isfinite(speed) and math.isfinite(solar) and speed >= 2.5 and solar >= 0):
        raise ValueError("Outside supported SRDT range")
    col = sum(speed >= b for b in (3, 5, 6))
    if solar >= 925:
        return (1, 2, 3, 3)[col]
    if solar >= 675:
        return (2, 2, 3, 4)[col]
    return 3 if solar >= 175 and speed < 5 else 4


def isc_line(t, east, north, temp, pbl, solar):
    # CALPUFF guide Table 4-8, flow-to bearing, ISC hour 1..24 ends on the right boundary.
    if not 200 < temp < 330 or not 20 < pbl <= 3000:
        raise ValueError("Invalid surface temperature or mixing height")
    wd = math.degrees(math.atan2(east, north)) % 360
    speed = math.hypot(east, north)
    stab = srdt(speed, solar)
    return (f"{t:%y%m%d}{t.hour+1:2d}{wd:9.4f}{speed:9.4f}{temp:6.1f}"
            f"{stab:2d}{pbl:7.1f}{pbl:7.1f}")


def stations(folder):
    data = (folder / "captex1.txt").read_bytes()
    obs, _ = arl.receivers(data)
    obs = {k: v for k, v in obs.items() if START <= k[1] and k[1] + arl.HOUR * k[2] <= END}
    ids = {k[0] for k in obs}
    places = {}
    for line in data.decode("ascii").splitlines()[2:]:
        parts = line.split()
        if parts and parts[-1] in ids:
            places[parts[-1]] = (float(parts[6]), float(parts[5]))
    return dict(sorted(places.items())), obs



def profile(data, center, gamma):
    """Estimate air-column height by two diagnostic reconstructions, not a CALMET sounding."""
    layers = unpack(data)
    _, s = next(layers)
    y, x = center
    a = gamma[center]
    pressure = s["PRSS"][center]
    density_temp = None
    height, top, bottom = 0.0, 0.0, 1.0
    dry_mass = (s["MUBA"][center] + s["MUPE"][center]) / 9.81
    timestamp = arl.parse_header(data[:arl.INDEX])[0]
    for layer, (eta, v) in enumerate(layers, start=1):
        p = v["PRES"][center] + v["PPRE"][center]
        q = v["SPHU"][center]
        t = v["THET"][center] * (p / 1000) ** (287.05 / 1004.0)
        if not (0 < p < pressure and 0 < eta < bottom and 0 <= q < 0.1 and 180 < t < 340):
            raise ValueError("Non-monotone or out-of-range profile")
        tv = t * (1 + q / 0.622) / (1 + q)
        height += 287.05 / 9.81 * (tv if density_temp is None else (density_temp + tv)/2) * math.log(pressure/p)
        dz = (bottom - eta) * dry_mass * 287.05 * tv * (1 + q) / (100 * p)
        u = np.s_[y, x:x+2]
        w = np.s_[y:y+2, x]
        ug = np.mean(v["UWND"][u] * s["MSFU"][u] / s["MUU0"][u])
        vg = np.mean(v["VWND"][w] * s["MSFV"][w] / s["MUV0"][w])
        yield dict(utc=timestamp.isoformat()+"Z", layer=layer, eta_top=eta,
                   pressure_est_hpa=round(p, 3), temperature_est_k=round(t, 3),
                   height_est_agl_m=round(height, 3), height_mass_est_agl_m=round(top+dz/2, 3),
                   height_est_msl_m=round(height+s["SHGT"][center], 3),
                   east_est_ms=round(ug*math.cos(a) + vg*math.sin(a), 4),
                   north_est_ms=round(vg*math.cos(a) - ug*math.sin(a), 4))
        pressure, density_temp, top, bottom = p, tv, top + dz, eta


def setup(folder, cache, measured=None):
    lon, lat, gamma = upper.grid()
    def closest(x, y):
        dist = np.hypot((lon-x)*np.cos(np.deg2rad(y)), lat-y)
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        if dist[idx] > 0.1:
            raise ValueError("Point outside AWRF domain")
        return idx

    j = closest(-84.05, 39.80)
    places, obs = stations(folder)
    samples, layers_out, inputs = [], [], []
    for hour in range(10, 11 + HOURS):
        data = acquire(folder, cache, hour)
        layers_out.extend(profile(data, j, gamma))
        inputs.append(dict(utc=layers_out[-1]["utc"], prefix_bytes=len(data), sha256=arl.sha(data)))
        layers = unpack(data)
        _, s = next(layers)
        height = s["SHGT"][j]
        if not samples:
            receptors = []
            for k, xy in places.items():
                x, y = PROJ(*xy)
                if not (-100 < x/1000 < 1300 and -100 < y/1000 < 900):
                    raise ValueError("Receiver outside CALPUFF domain")
                receptors.append(f"! X = {x/1000:.4f},{y/1000:.4f},{s['SHGT'][closest(*xy)]:.2f},0 ! !END!")
        u, v = s["U10M"][j], s["V10M"][j]
        a = gamma[j]
        samples.append(np.array([u*math.cos(a) + v*math.sin(a), v*math.cos(a) - u*math.sin(a),
                                 s["T02M"][j], s["HPBL"][j], s["DSWF"][j]]))
    if measured is not None:
        if measured.shape != (len(samples), 3) or not np.isfinite(measured).all():
            raise ValueError("Expected collocated east, north, temperature")
        for sample, obs in zip(samples, measured):
            sample[:3] = 0.5 * (sample[:3] + obs)
    lines = ["     0     83      0     83"]
    for n, (a, b) in enumerate(zip(samples, samples[1:])):
        lines.append(isc_line(START + n*arl.HOUR, *((a + b)/2)))
    return lines, receptors, height, layers_out, inputs


def config(template, height, receptors):
    settings = dict(IBYR=1983, IBMO=9, IBDY=18, IBHR=18, XBTZ=0, IRLG=HOURS,
                    NSPEC=1, NSE=1, METFM=2, MCTADJ=0, MBDW=0, MCHEM=0,
                    MWET=0, MDRY=0, MTURBVW=0, IDRY=0, IWET=0, IVIS=0,
                    PMAP="LCC", DATUM="WGS-84", RLAT0="39.8N", RLON0="84.05W",
                    XLAT1="35N", XLAT2="45N", NX=70, NY=50, NZ=1, XORIGKM=-100,
                    YORIGKM=-100, DGRIDKM=20, IECOMP=70, JECOMP=50, LSAMP="F",
                    IBSAMP=1, JBSAMP=1, IESAMP=70, JESAMP=50,
                    ELEVIN=f"{height:.2f}", XLATIN=39.8, XLONIN=-84.05,
                    NPT1=0, NVL1=1, NSVL1=1, NREC=len(receptors), IPRTU=4)
    text = template.replace("* ISCDAT =             *", "! ISCDAT = ISCMET.DAT !")
    text = re.sub(r"! ZFACE = [^!]*!", "! ZFACE = 0,3000 !", text)
    for key, value in settings.items():
        text, count = re.subn(rf"! *{key} *= *[^!\n]+!", f"! {key} = {value} !", text)
        if count != 1:
            raise ValueError(f"Ambiguous input {key}")
    text = re.sub(r"(?ms)^ *1 ! SRCNAM = STK1.*?!END!", "", text)
    parts = text.split("INPUT GROUP:")
    for idx in (4, 6, 8, 9, 11):
        parts[idx] = re.sub(r"(?m)^! *(?:CSPEC|SO2|SO4|NO|NO2|NO3|HNO3|PM10) *=.*\n", "", parts[idx])
    parts[4] = parts[4].replace("Subgroup (3a)", "Subgroup (3a)\n! CSPEC = PMCH ! !END!\n! PMCH = 1,1,1,0 !")
    parts[6] = parts[6].replace("SPECIES (or GROUP for combined species) LIST FOR OUTPUT OPTIONS", "SPECIES (or GROUP for combined species) LIST FOR OUTPUT OPTIONS\n! PMCH = 1,1,0,0,0,0,0 !")
    text = "INPUT GROUP:".join(parts)
    hours = ",".join("1" if 17 <= hour < 20 else "0" for hour in range(24))
    source = f"! SRCNAM = CAPTEX1 ! ! X = 0,0,10,{height:.2f},1,1,{208000/10800:.9f} ! !END!"
    variation = f"! SRCNAM = CAPTEX1 ! ! IVARY = 1 ! ! PMCH = {hours} ! !END!"
    for group, lines in [("16b", source), ("16c", variation), ("17b", "\n".join(receptors))]:
        label = "Subgroup (" + group + ")"
        text = text.replace(label, label + "\n" + lines)
    return text


def run(folder, cache, reference, output, evidence, measured=None, source_name=None):
    template = (reference / "CPUF.INP").read_bytes()
    exe = (reference / "calpuff.exe").read_bytes()
    if arl.sha(template) != CONTROL_HASH or arl.sha(exe) != ENGINE_HASH:
        raise ValueError("Expected CALPUFF 5.8.5 EPA inputs")
    output.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    met, sites, height, profiles, inputs = setup(folder, cache, measured)
    (output / "calpuff.exe").write_bytes(exe)
    (output / "ISCMET.DAT").write_text("\n".join(met)+"\n", encoding="ascii")
    (output / "CPUF.INP").write_text(config(template.decode("ascii").replace("\r\n", "\n").replace("CALPUFF Demonstration Run", "CAPTEX-1 ISC source-column diagnostic"), height, sites), encoding="ascii")
    result = subprocess.run([str((output / "calpuff.exe").resolve()), "CPUF.INP"], cwd=output,
                            creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    (output / "run.log").write_bytes(result.stdout)
    result.check_returncode()
    print(verify(folder, output, evidence, source_name or ('grid_station_50_50' if measured is not None else 'grid')))
    write_csv(evidence/"profiles.csv", profiles)
    write_csv(evidence/"inputs.csv", inputs)
    (evidence/"ISCMET.txt").write_bytes((output/"ISCMET.DAT").read_bytes())

def parse_output(text, nstations):
    lines = text.splitlines()
    if "End of run" not in text or any(token in text for token in ("QA ALERT", "FATAL", "ERROR in subr.")):
        raise ValueError("Missing completion marker or CALPUFF alerts")
    rows = []
    for idx, line in enumerate(lines):
        if "DISCRETE RECEPTOR CONCENTRATIONS" not in line:
            continue
        expected = START + (len(rows)+1)*arl.HOUR
        if ("(ng/m**3)" not in line or lines[idx+1].split() != ["Receptor", "No.", "PMCH"]
                or list(map(int, re.findall(r":\s*(\d+)", line))) != [
                    expected.year, expected.month, expected.day, expected.timetuple().tm_yday, expected.hour]):
            raise ValueError("Wrong unit, species or timestamp")
        conc = []
        for station in range(nstations):
            ident, value = lines[idx+2+station].split()
            if int(ident) != station+1 or not 0 <= float(value) < float("inf"):
                raise ValueError("Invalid concentration or station")
            conc.append(float(value) * 1000.0)
        rows.append(conc)
    if len(rows) != HOURS:
        raise ValueError("Incomplete concentration time series")
    return np.asarray(rows)


def paired(folder, values):
    sites, observed = stations(folder)
    indices = {station: i for i, station in enumerate(sites)}
    if values.shape != (HOURS, len(sites)):
        raise ValueError("Concentration shape mismatch")
    for (site, t, duration), measured in sorted(observed.items()):
        first = (t-START)//arl.HOUR
        window = values[first:first+duration, indices[site]]
        if len(window) != duration:
            raise ValueError("No partial window scoring")
        yield dict(station=site, start_utc=t.isoformat()+"Z", hours=duration,
                   measured_pg_m3=measured, model_pg_m3=float(window.mean()))


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(folder, output, evidence, source_name):
    sites, observations = stations(folder)
    messages = (output / "run.log").read_text(encoding="ascii")
    emitted = re.findall(r"(?m)^\s*(1983\d{5}) +\d+ +(\d+)\s*$", messages)
    if len(emitted) != HOURS:
        raise ValueError("Missing hourly release record")
    for n, (code, count) in enumerate(emitted):
        if code != (START + (n+1)*arl.HOUR).strftime("%Y%j%H") or (int(count) > 0) != (n < 3):
            raise ValueError("Wrong release hours")
    text = (output / "CPUF.LST").read_text(encoding="latin1")
    mass = float(re.search(r"qvl1\s*=\s*(\S+)", text)[1]) * 10800 / 1000
    if not math.isclose(mass, 208, abs_tol=0.001):
        raise ValueError("Wrong tracer mass")
    values = parse_output(text, len(sites))
    pairs = list(paired(folder, values))
    obs = np.asarray([p["measured_pg_m3"] for p in pairs])
    sim = np.asarray([p["model_pg_m3"] for p in pairs])
    if not (output / "CPUF.CON").stat().st_size:
        raise ValueError("Empty concentration binary")
    evidence.mkdir(exist_ok=True, parents=True)
    write_csv(evidence/"paired.csv", pairs)
    report = dict(status="SINGLE_COLUMN_DIAGNOSTIC_ONLY", solver="CALPUFF 5.8.5",
                  input_type=source_name,
                  met_mode="ISC, horizontally uniform, nominal near-surface wind", start_utc=START.isoformat()+"Z",
                  end_exclusive_utc=END.isoformat()+"Z", hours=HOURS, emitted_puffs=[int(x[1]) for x in emitted],
                  release_mass_kg=round(mass, 3), receptor_count=len(sites), station_hours=values.size,
                  windows=len(observations), measured_positive=int((obs > 0).sum()),
                  model_positive=int((sim > 0).sum()), joint_positive=int(((obs > 0) & (sim > 0)).sum()),
                  rmse_pg_m3=round(float(np.mean((sim-obs)**2)**0.5), 4),
                  mae_pg_m3=round(float(np.mean(np.abs(sim-obs))), 4), source_obs_sha256=arl.sha(
                      (folder/"captex1.txt").read_bytes()),
                  sha256={p: arl.sha((output/p).read_bytes()) for p in
                          ("CPUF.INP", "ISCMET.DAT", "CPUF.CON", "CPUF.LST", "calpuff.exe")})
    (evidence / "run.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "cache", "reference", "output", "evidence"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
