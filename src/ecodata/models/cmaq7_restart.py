"""Check EPA EQUATES 12US1 restarts before staging a 2018 seasonal CCTM run.

The optional network step requests bounded diagnostic ranges only. Full restarts,
MCIP, emissions and boundary conditions are still necessary for production.
"""
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import argparse
import json
import struct

import numpy as np

RELEASE = "v532_cb6r3_ae7_aq_WR413_MYR_STAGE_2018_12US1"
FOLDER = "https://drive.google.com/drive/folders/1H9Nw88ZXGwCm2Iegx5UAI1V_17wApeJx"
URL = "https://drive.usercontent.google.com/download"
OBJECTS = {
    "20180101": "1XseRalXY9ZGI9H_O6wjgFS1RuWb77N0N",
    "20180115": "1aZr1wAKHxnNbN06sNf6OaKykfecYyKQW",
    "20180401": "1RIrr7WpDrLSv1qIeCwaaIQ241tYNEVC1",
    "20180415": "12mTjpIBBIbaF0u_tFu-oOOMr2GEIuB8S",
    "20180701": "1Ohf7BAuYFDlI5ndMLN7znPf1ylLlJguZ",
    "20180715": "1IqSOj8WAJBChAbptDQW7cW4JOq9Ip6zC",
    "20181001": "139RyoYTHfdmFeQB7Yq0irxOOLr9d5AQa",
    "20181015": "1Ilk_mt74ziU7xD2lEmIKB2U6zYNmda71",
}
# SHA-256 of header followed by layer bytes. Prevent stale or cross-date cache reuse.
RANGE_HASH = {
    "20180101": "d3e4d6fc54a042d007253897f3337cf01b5da4f471c4d15fd681961aca6c26b1",
    "20180115": "50d49f25d008a02987b892e33c56277e16d6e02101122e8b69d1be84049bf49f",
    "20180401": "799a5adf193f5cf7a8bd9dd8c176bcb8b95c87516352a099e965db5049148edd",
    "20180415": "76262d71305b9659830bbb9c3c17a4c81edb42a20507c938c35ee5cc1cc0b703",
    "20180701": "1e2bc534005711fdf458bb6235ad24c48ea708f33f859f7b5d8b3c8c1d353ee4",
    "20180715": "42dc2795228f36ed396a74319295b25c954252dff2b5c12f6c1b6dc7bcfd813a",
    "20181001": "3d92b0d69c69536831fc28b606246bf8f81a7c0f6b8d2ea373a26572cbce340d",
    "20181015": "783f53a61f6edda5601c14959ff9793fb385ee3579a901bcf6a84007a3b7788a",
}
HEADER, ROWS, COLS, SIZE = 196608, 299, 459, 4303945792
GRID = dict(GDTYP=2, P_ALP=33, P_BET=45, P_GAM=-97, XCENT=-97, YCENT=40,
            XORIG=-2556000, YORIG=-1728000, XCELL=12000, YCELL=12000)


class _Form(HTMLParser):
    action = None

    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "form" and d.get("id") == "download-form":
            self.action = d.get("action")
        if tag == "input" and d.get("type") == "hidden" and d.get("name"):
            self.fields[d["name"]] = d.get("value")


def _range(object_id, start, size):
    import requests
    span = f"{start}-{start+size-1}"
    params = dict(id=object_id, export="download")
    with requests.Session() as client:
        for _ in range(2):
            with client.get(URL, params=params, headers={"Range": "bytes="+span,
                            "Accept-Encoding": "identity"}, stream=True, timeout=45) as reply:
                reply.raise_for_status()
                if reply.status_code == 206 and reply.headers.get("Content-Range") == f"bytes {span}/{SIZE}":
                    data = reply.raw.read(size+1)
                    if len(data) == size:
                        return data
                    raise ValueError("Incomplete EPA range")
                if "text/html" not in reply.headers.get("Content-Type", ""):
                    break
                form = _Form()
                form.feed(reply.raw.read(65536).decode("utf8", errors="replace"))
                if form.action != URL or form.fields.get("id") != object_id:
                    break
                params = form.fields
    raise ValueError("EPA object identity, size or range mismatch")


def window(sdate, stime, flags, target):
    flag = np.asarray(flags)
    if flag.shape != (1, 224, 2) or not np.all(flag == [sdate, stime]):
        raise ValueError("Inconsistent CCTM TFLAG")
    stamp = datetime.strptime(f"{int(sdate):07d}{int(stime):06d}", "%Y%j%H%M%S")
    if stamp.strftime("%Y%j%H%M%S") != f"{int(sdate):07d}{int(stime):06d}":
        raise ValueError("Invalid restart date")
    stamp = stamp.replace(tzinfo=timezone.utc)
    hours = (target - stamp).total_seconds() / 3600
    return dict(start_utc=stamp.isoformat(), target_utc=target.isoformat(),
                offset_hours=hours, action="reject_future" if hours < 0 else
                "spin_up_required" if hours > 0 else "time_match_only")


def inspect_header(buf, target):
    from netCDF4 import Dataset
    if len(buf) != HEADER or buf[:4] != b"CDF\x02":
        raise ValueError("Expected 12US1 NetCDF classic 64-bit offsets")
    with Dataset("CGRID", memory=buf) as ds:
        if any(getattr(ds, k, None) != v for k, v in GRID.items()):
            raise ValueError("Not EQUATES 12US1")
        field = ds["O3"]
        if (field.shape != (1, 35, ROWS, COLS) or field.dimensions != ("TSTEP","LAY","ROW","COL")
                or field.units.strip() != "ppmV" or field.dtype != np.dtype("f4")):
            raise ValueError("Unexpected O3 dimensions, unit or type")
        info = window(ds.SDATE, ds.STIME, ds["TFLAG"][:].filled(-1), target)
    # Walk the CDF2 O3 descriptor. Limit this partial reader to the pinned layout.
    i = buf.index(b"\0\0\0\2O3\0\0") + 8
    if struct.unpack_from(">I", buf, i)[0] != 4 or struct.unpack_from(">I", buf, i+20)[0] != 12:
        raise ValueError("Unexpected variable descriptor")
    count = struct.unpack_from(">I", buf, i+24)[0]
    i += 28
    for _ in range(count):
        n = struct.unpack_from(">I", buf, i)[0]
        i += 4 + (n+3)//4*4
        kind, length = struct.unpack_from(">II", buf, i)
        if kind != 2:
            raise ValueError("Unexpected non-text O3 attribute")
        i += 8 + (length+3)//4*4
    kind, size, offset = struct.unpack_from(">IIQ", buf, i)
    if (kind, size, offset) != (5, 35*ROWS*COLS*4, 57709252):
        raise ValueError("Unexpected 12US1 O3 offset")
    return info, offset


def ozone(buf):
    if len(buf) != ROWS*COLS*4:
        raise ValueError("Incomplete O3 layer")
    a = np.frombuffer(buf, ">f4").astype("f8").reshape(ROWS, COLS)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() >= 1.e20:
        raise ValueError("Invalid surface O3")
    return a*1000.


def check(folder, label, fetch=False, layers=None):
    name = f"CCTM_CGRID_{RELEASE}_{label}.nc"
    target = datetime.strptime(label[:6]+"15", "%Y%m%d").replace(tzinfo=timezone.utc)
    full = folder/name
    if full.exists() and full.stat().st_size != SIZE:
        raise ValueError("Incomplete restart file")

    def read(suffix, start, size):
        if full.is_file():
            with full.open("rb") as stream:
                stream.seek(start)
                return stream.read(size)
        part = folder/(name+suffix)
        if not part.exists() and fetch:
            part.write_bytes(_range(OBJECTS[label], start, size))
        if part.stat().st_size != size:
            raise ValueError("Unexpected diagnostic size")
        return part.read_bytes()

    head = read(".bin", 0, HEADER)
    row, offset = inspect_header(head, target)
    raw = read(".o3", offset, ROWS*COLS*4)
    if sha256(head+raw).hexdigest() != RANGE_HASH[label]:
        raise ValueError("Unverified EQUATES ranges for "+label)
    a = ozone(raw)
    if layers is not None:
        layers.append(a)
    return dict(row, file=name, object_id=OBJECTS[label], full_file_present=full.is_file(),
                header_sha256=sha256(head).hexdigest(), surface_sha256=sha256(raw).hexdigest(),
                surface_cells=a.size, min_ppbv=a.min().item(), mean_ppbv=a.mean().item(),
                max_ppbv=a.max().item(), offset=offset)


def export_surface(path, rows, layers):
    """Materialize diagnostics on the native projected cell centers, never a CCTM IC."""
    import xarray as xr
    if path.exists():
        raise FileExistsError(path)
    stamps = np.array([datetime.fromisoformat(r["start_utc"]).astimezone(timezone.utc)
                       .replace(tzinfo=None) for r in rows], dtype="datetime64[s]")
    if not np.all(np.diff(stamps) > np.timedelta64(0, "s")):
        raise ValueError("Duplicate or unordered restart clocks")
    x = GRID["XORIG"]+(np.arange(COLS)+.5)*GRID["XCELL"]
    y = GRID["YORIG"]+(np.arange(ROWS)+.5)*GRID["YCELL"]
    ds = xr.Dataset({"O3": (("time","y","x"), np.stack(layers),
                     dict(units="ppbv", long_name="Surface ozone, model layer 1"))},
                    coords=dict(time=stamps, x=("x", x, {"units":"m"}), y=("y", y, {"units":"m"})),
                    attrs=dict(GRID, source=FOLDER, release=RELEASE, timezone="UTC",
                               usage="Surface diagnostic only. Not a CCTM restart."))
    with path.open("xb") as stream:
        stream.write(ds.to_netcdf(engine="scipy"))
    with xr.open_dataset(path, engine="scipy") as saved:
        xr.testing.assert_identical(ds, saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true", help="fetch missing public diagnostic ranges")
    parser.add_argument("--surface", type=Path, help="optional new diagnostic NetCDF")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    rows, layers = [], []
    for label in OBJECTS:
        rows.append(check(args.folder, label, args.fetch, layers))
        print(label, rows[-1]["start_utc"], rows[-1]["action"], flush=True)
    if args.surface:
        export_surface(args.surface, rows, layers)
    record = dict(release=RELEASE, source=FOLDER, grid=GRID, diagnostic_only=True, records=rows)
    (args.folder/"restart.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
