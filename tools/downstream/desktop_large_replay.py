"""Desktop replay experiment with real files, no lowered cache threshold or network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import netCDF4
import numpy as np


def recipe():
    return dict(key="p",records={
        "s0":dict(operation="source",parents=[],parameters=dict(source="source0")),
        "s1":dict(operation="source",parents=[],parameters=dict(source="source1")),
        "f":dict(operation="fusion.series_missing_fallback",parents=["s0","s1"],
                 parameters=dict(primary_index=0)),
        "p":dict(operation="constraint.series_nonnegative",parents=["f"],parameters={})})


def main(root):
    import psutil
    from ecodata.desktop.grid_replay import replay
    from ecodata.desktop.scan import inventory
    from ecodata.desktop.service import export_bundle
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph

    (root/"profile").mkdir(parents=True)
    os.environ["LOCALAPPDATA"] = str((root/"profile").resolve())
    folder = root/"sources"
    folder.mkdir()
    paths = [folder/f"{i}.nc" for i in range(2)]
    events = {}
    missing = 0
    n, width, batch = 1024, 512, 8
    clock = time.perf_counter()
    def mark(key):
        nonlocal clock
        events[key] = round(time.perf_counter()-clock,3)
        print(key,events[key],flush=True)
        clock = time.perf_counter()

    for i,path in enumerate(paths):
        with netCDF4.Dataset(path,"w") as ds:
            ds.source_id = f"source{i}"
            ds.crs = "EPSG:4326"
            for d, coords in (("time",np.arange(n)), ("lat",np.linspace(20,25,width)),
                              ("lon",np.linspace(90,95,width))):
                ds.createDimension(d,len(coords))
                ds.createVariable(d,"f8",(d,))[:] = coords
            ds["time"].units="hours since 2000-01-01"
            ds["time"].calendar="standard"
            rain = ds.createVariable("rain","f4",("time","lat","lon"),fill_value=False,
                                     chunksizes=(batch,width,width))
            rain.setncatts(dict(units="mm",physical_variable="precipitation_amount",
                                spatial_semantics="grid_estimate",temporal_semantics="instantaneous"))
            if i==1:
                ds.createVariable("unrelated","f4",rain.dimensions,chunksizes=(batch,width,width))
            for t in range(0,n,batch):
                k = np.arange(t*width**2,(t+batch)*width**2,dtype="int32")
                a = ((k%64)*.25 + i*20).astype("f4")
                if not i:
                    mask = k%13==0
                    missing += int(mask.sum())
                    a[mask] = np.nan
                rain[t:t+batch] = a.reshape(batch,width,width)
    mark("inputs")
    receipt = stream_frozen_graph(paths,"rain",recipe(),root/"original.nc",block_frames=batch,
                                  model_constraints={"nonnegative":True})
    mark("original")
    scan = dict(path=folder,signature=tuple(inventory(folder)),rows=[
        dict(format="NetCDF",ref=(p,"",None,None),bytes=p.stat().st_size) for p in reversed(paths)])
    def interrupt(message):
        if "800/1024" in message:
            raise InterruptedError("Expected simulated interruption")
    def unpublished():
        return not any((root/"retry"/f).exists() for f in ("reproduced.nc","reproduced.receipt.json"))
    try:
        replay(scan, receipt, root/"retry", interrupt)
        raise AssertionError("No interruption")
    except InterruptedError:
        assert unpublished()
    slabs = list((root/"profile").rglob("*.slab"))
    if len(slabs)!=100:
        raise ValueError("Did not write 100 checkpoints")
    with (slabs[0].parent/"0.slab").open("r+b") as f:
        f.seek(-1,2)
        last = f.read(1)
        f.seek(-1,2)
        f.write(bytes([last[0]^1]))
    mark("interrupted")
    try:
        replay(scan, dict(receipt,sha256_numeric="0"*64),root/"retry",lambda _:None)
        raise AssertionError("Invalid receipt accepted")
    except ValueError as exc:
        if "sha256_numeric" not in str(exc):
            raise
    if not unpublished() or len(list((root/"profile").rglob("*.slab")))!=128:
        raise ValueError("Unexpected partial publication or checkpoint loss")
    mark("rejected_changed_digest")
    result = replay(scan,receipt,root/"retry",lambda _:None)
    report = result["original_report"][0]
    if list((root/"profile").rglob("*.slab")) or report["checkpoints"]["reused"]!=128:
        raise ValueError("Unexpected checkpoint state")
    mark("recovered")
    dst = root/"download.zip"
    export_bundle(result,dst)
    with ZipFile(dst) as archive:
        with archive.open("reproduced.nc") as f, result["grid_product"].open("rb") as nc:
            h=hashlib.file_digest(f,"sha256").hexdigest()
            if h!=hashlib.file_digest(nc,"sha256").hexdigest():
                raise ValueError("Wrong exported grid")
        if json.loads(archive.read("replay.json"))!=report:
            raise ValueError("Wrong exported receipt")
    mark("exported")
    count=0
    with netCDF4.Dataset(result["grid_product"]) as ds:
        for t in range(0,n,batch):
            values = np.asarray(ds["rain"][t:t+batch]).ravel()
            index = np.arange(count,count+values.size)
            expected = (index%64)/4.+20.*(index%13==0)
            np.testing.assert_array_equal(values,expected)
            count+=values.size
    mark("oracle")
    if count!=n*width**2 or count!=report["values_read_back"]:
        raise ValueError("Incomplete output")
    audit = dict(synthetic=True, original_numeric=receipt["sha256_numeric"], receipt=report,
                 seconds=events, input_payload_each=count*4, missing_primary=missing,
                 uniquely_checked=count, exported_sha256=h, bad_receipt_published=False,
                 interrupted_after=100, corrupted_slabs=1, remaining_slabs=0,
                 peak_working_set_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None))
    (root/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",
                                    encoding="utf8", newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    main(cli.parse_args().root)
