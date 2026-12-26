"""Audit NAM atmo.cli chronology and compare archived EPA TDep grid samples.

Read-only source diagnostic. This module never writes or extends a model input.
"""
import argparse
from hashlib import sha256

from swat_forcing_coverage import parse_annual, SPECIES
from swat_native import digest
from swat_round3 import rows, table, OLD

import re
import numpy as np
from zipfile import ZipFile
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=65536)
def decimal(token):
    """Decode paired decimal digits in a compressed Arc/Info numeric field."""
    fmt = token[0]-33
    if not 0<=fmt<90:
        raise ValueError("Unknown number")
    exponent,point = divmod(fmt,15)
    digits = iter(token[1:])
    parts = []
    for code in digits:
        pair=code-33
        if pair==92:
            pair+=next(digits)-33
        if not 0<=pair<=99:
            raise ValueError("Bad digit")
        parts.append(f"{pair:02d}")
    raw="".join(parts)
    if fmt>=45:
        raw=raw[:-1]
    mark=("","E+","E-")[exponent%3]
    if point:
        raw=raw[:point]+"."+raw[point:]
    if mark:
        raw=raw[:-2]+mark+raw[-2:]
    return raw.encode("ascii")


def fields(line):
    line=re.sub(rb"~ .",b" ",line).replace(b"~-",b" -")
    return re.sub(rb"~([^ ~]+)",lambda m:decimal(m[1]),line).split()


def read(path):
    """Only for the pinned single-precision EPA Albers E00 rasters in sources.csv."""
    with ZipFile(path) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 25_000_000:
            raise ValueError("Unexpected grid archive")
        buf=b"".join(z.read(path.stem+".e00").splitlines()[1:]).split(b"~}")
    projection=b"".join(buf[223206:])
    if not all(tag in projection for tag in (b"METERS",b"GRS~!4q",b" 29 30 ",b" 45 30 ",b"-96  0 ",b" 23  0 ")):
        raise ValueError("Unexpected projection")
    shape=[fields(line) for line in buf[:5]]
    if (shape[0]!=[b"GRD",b"2"] or shape[1][:2]!=[b"1440",b"775"]
            or buf[223205]!=b"EOG" or b"ALBERS" not in b"".join(buf[223206:])):
        raise ValueError("Unexpected archived grid")
    x0,y0=map(float,shape[3])
    x1,y1=map(float,shape[4])
    dx,dy=map(float,shape[2])
    if not (dx==dy==4134.354 and abs(x1-x0-1440*dx)<.01 and abs(y1-y0-775*dy)<.01):
        raise ValueError("Unexpected extent")
    def lookup(x,y):
        i,j=int((y1-y)//dy),int((x-x0)//dx)
        if not (0<=i<775 and 0<=j<1440):
            raise ValueError("Outside grid")
        group,offset=divmod(i*1440+j,5)
        cell=fields(buf[5+group])
        if len(cell)!=5:
            raise ValueError("Partial row")
        result=float(cell[offset])
        if not np.isfinite(result) or result<0:
            raise ValueError("Missing field")
        return result
    return lookup

PRODUCT = "https://gaftp.epa.gov/castnet/tdep/Archived_grids/2018_02_archive_grids/"
ROOT = OLD.parents[1]/"followup/swat5"
LAYERS = ("nh4_ww","no3_ww","precip_ww","nh4_dw","no3_dw","nred_dw","noxi_dw")
YEARS = (2000,2015,2019)


def grid_catalog(folder):
    """Verify the historical version before using a compressed grid."""
    expected = {f"{key}-{year}.zip" for key in LAYERS for year in YEARS}
    for row in rows(ROOT/"sources.csv"):
        f = row["file"]
        if (f not in expected or row["url"] != PRODUCT + f.split("-")[0] + "/" + f or
                digest(folder/f) != row["sha256"]):
            raise ValueError("Unexpected historic product")
        expected.remove(f)
    if expected:
        raise ValueError("Missing grids")


def chronology(history):
    """Count repeated blocks and test consistency with a rounded 16-year mean."""
    a = np.asarray(history,dtype=float)
    if a.ndim!=2 or a.shape[1]!=60 or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError("Invalid 1960–2019 annual table")
    delta = np.abs(a[:,40:56].mean(axis=1)-a[:,0])
    return dict(series=len(a),
                early_constant=int(np.all(a[:,:40]==a[:,0,None],axis=1).sum()),
                late_equal_early=int(np.all(a[:,56:]==a[:,0,None],axis=1).sum()),
                varying_in_2000_2015=int((np.ptp(a[:,40:56],axis=1)>0).sum()),
                max_mean_gap=round(float(delta.max()),9),
                within_rounding=int((delta<=.001+1e-12).sum()))


def projects(archive, target):
    registered=rows(OLD.parent/"calendar/2020/forcing_coverage.csv")
    history,locations,summary=[],[],[]
    for row in registered:
        h=row["huc"]
        with ZipFile(archive/"basins"/(h+".zip")) as z:
            blob=z.read("atmo.cli")
            first,last,stations,trailing=parse_annual(blob,archival=True)
            if ((first,last)!=(1960,2019) or sha256(blob).hexdigest()!=row["atmo_sha256"]
                    or len(stations)!=int(row["stations"]) or len(trailing)!=4*len(stations) or not all(trailing)):
                raise ValueError("Original history changed")
            for name, values in stations.items():
                with z.open(name+".pcp") as f:
                    if next(f).strip().decode()!=name+".pcp" or next(f).split()[2:4]!=[b"LAT",b"LONG"]:
                        raise ValueError("Weather file mismatch")
                    _,_,lat,lon,_=next(f).split()
                locations.append((float(lon),float(lat)))
                history.append([values[k] for k in SPECIES])
            summary.append(dict(huc=h,**chronology(np.array(history[-len(stations):]).reshape(-1,60))))
    if len(registered)!=132 or len(history)!=5779:
        raise ValueError("Different original roster")
    table(target/"chronology.csv",summary)
    a=np.asarray(history)
    table(target/"annual.csv",[dict(year=1960+i,series=a.shape[0]*4,
                                   unequal_to_1960=int((a[:,:,i]!=a[:,:,0]).sum())) for i in range(60)])
    return a, locations


def compare(historical, locations, folder, target):
    from rasterio.warp import transform
    grid_catalog(folder)
    xy=list(zip(*transform("EPSG:4326","EPSG:5070",*zip(*locations)),strict=True))
    results=[]
    for year in YEARS:
        old=historical[:,:,year-1960]
        grid={}
        for key in LAYERS:
            lookup=read(folder/f"{key}-{year}.zip")
            grid[key]=np.array([lookup(x,y) for x,y in xy])
        if (grid["precip_ww"]<=0).any():
            raise ValueError("Zero or negative annual rain")
        for key,i in (("nh4_ww",0),("no3_ww",1),("nh4_dw",2),("no3_dw",3),("nred_dw",2),("noxi_dw",3)):
            # kg N/ha divided by annual cm of rain needs a factor of 10 to give mg N/L.
            sample=10*grid[key]/grid["precip_ww"] if i<2 else grid[key]
            nam=old[:,i]
            results.append(dict(year=year,nam_field=SPECIES[i],epa_field=key,
                                unit="mg-N/L" if i<2 else "kg-N/ha/y",n=len(nam),
                                nam_mean=round(float(nam.mean()),8),sample_mean=round(float(sample.mean()),8),
                                pearson=round(float(np.corrcoef(nam,sample)[0,1]),8),
                                mae=round(float(np.abs(nam-sample).mean()),8),
                                matches_at_three_decimals=int((np.round(sample,3)==nam).sum())))
    table(target/"crosscheck.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--grids",type=Path)
    args=p.parse_args()
    history,locations=projects(args.archive,args.destination)
    if args.grids:
        compare(history,locations,args.grids,args.destination)
