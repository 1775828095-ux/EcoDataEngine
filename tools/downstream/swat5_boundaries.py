"""Compare two source years for sensitivity to spatial aggregation on the fixed NEXT HUC8s."""
from pathlib import Path
import argparse
import json
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Polygon, Point, box

from swat5_forcing import (grid_catalog, read, parse_annual, digest, table, rows, ROOT)
from swat5_replay import NEXT

WBD = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/6/query?"
KEYS = ("nred_dw", "noxi_dw", "nh4_ww", "no3_ww")
FIELDS = ("nh4_dry", "no3_dry","nh4_wet","no3_wet")


def query(h):
    return WBD + urlencode(dict(where="huc12 LIKE '"+h+"%'", outFields="huc12",
                                returnGeometry="true", outSR=5070, f="json"))


def cells(rings):
    """Intersection areas and cell-center inclusion in equal-area coordinates."""
    shape = Polygon()
    for ring in rings:
        part = Polygon(ring)
        if not part.is_valid:
            raise ValueError("Invalid boundary")
        shape = shape.symmetric_difference(part)
    if not shape.is_valid or shape.area <= 0:
        raise ValueError("Empty or invalid polygon")
    xmin, ymin, xmax, ymax = shape.bounds
    x0, y0, dx = -2950369.148, 115686.836, 4134.354
    pieces = []
    for i in range(int((xmin-x0)//dx), int((xmax-x0)//dx)+1):
        for j in range(int((ymin-y0)//dx), int((ymax-y0)//dx)+1):
            x, y = x0+i*dx, y0+j*dx
            a = shape.intersection(box(x,y,x+dx,y+dx)).area
            if a > 0:
                xc, yc = x+dx/2, y+dx/2
                pieces.append((xc,yc,a,shape.covers(Point(xc,yc))))
    if not np.isclose(sum(p[2] for p in pieces),shape.area,rtol=1e-7,atol=0):
        raise ValueError("Overlapping or missing cell area")
    return pieces


def compare(archive, source, out):
    from rasterio.warp import transform
    grid_catalog(source/"archive")
    grids={y:[read(source/"archive"/(key+f"-{y}.zip")) for key in KEYS+("precip_ww",)]
           for y in (2015,2000)}
    expected = {r["huc"]:r["input_zip"] for r in rows(ROOT.parent/"swat4/coverage.csv")}
    locked = {r["huc"]:r["sha256"] for r in rows(ROOT/"wbd_sources.csv")}
    result=[]
    for h in NEXT:
        path=source/(h+".wbd.json")
        model=archive/"basins"/(h+".zip")
        if digest(model)!=expected[h] or digest(path)!=locked[h]:
            raise ValueError("Changed boundary or basin file")
        geo=json.loads(path.read_bytes())
        if geo.get("exceededTransferLimit") or geo["spatialReference"]["wkid"]!=5070:
            raise ValueError("Incomplete or incorrect WBD response")
        zones={f["attributes"]["huc12"]:f["geometry"]["rings"] for f in geo["features"]}
        if len(zones)!=len(geo["features"]):
            raise ValueError("Nonunique HUC12")
        with ZipFile(model) as z:
            _,_,series,_=parse_annual(z.read("atmo.cli"),archival=True)
            if set(zones)!=set(series):
                raise ValueError("Original and current HUC12 identifiers differ")
            for name,values in series.items():
                _,_,lat,lon,_=z.read(name+".pcp").splitlines()[2].split()
                xs,ys=transform("EPSG:4326","EPSG:5070",[float(lon)],[float(lat)])
                weights=cells(zones[name])
                area=np.array([w[2] for w in weights])
                centers=np.array([w[3] for w in weights])
                for year, layers in grids.items():
                    rain=np.array([layers[-1](x,y) for x,y,_,_ in weights])
                    rain_point=layers[-1](xs[0],ys[0])
                    if np.any(rain<=0) or rain_point<=0:
                        raise ValueError("Missing precipitation")
                    for key,label,get in zip(KEYS,FIELDS,layers[:-1],strict=True):
                        mass=np.array([get(x,y) for x,y,_,_ in weights])
                        wet=label.endswith("_wet")
                        vals=10*mass/rain if wet else mass
                        site=get(xs[0],ys[0])
                        # Numeric scale diagnostic only. A mass divided by 100 is NOT a concentration.
                        diagnostic=round(float(np.average(mass,weights=area))/100,9) if wet else ""
                        result.append(dict(huc=h,zone=name,year=year,nam_field=label,epa_field=key,
                                       nam=values[label][year-1960],cells=len(weights),
                                       centers=int(centers.sum()),point=round(10*site/rain_point,9) if wet else site,
                                       center_mean=round(float(vals[centers].mean()),9) if centers.any() else "",
                                       area_mean=round(float(np.average(vals,weights=area)),9),
                                       mass_div_100_diagnostic=diagnostic))
    table(out/"spatial.csv",result)
    summaries=[]
    for year in grids:
        for key in KEYS:
            for method in ("point","center_mean","area_mean","mass_div_100_diagnostic"):
                subset=[r for r in result if r["year"]==year and r["epa_field"]==key and r[method]!=""]
                if not subset:
                    continue
                a,b=np.array([(r["nam"],r[method]) for r in subset]).T
                summaries.append(dict(year=year,epa_field=key,method=method,n=len(a),
                                      numeric_mean_abs_gap=round(float(np.mean(np.abs(a-b))),8),
                                      matches_at_three_decimals=int((np.round(b,3)==a).sum())))
    table(out/"spatial_summary.csv",summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","source","destination"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    compare(args.archive,args.source,args.destination)
