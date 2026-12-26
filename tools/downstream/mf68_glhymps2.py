"""Trace the original NC-144 polygon ID through the GLHYMPS 2.0 attribute table."""
import argparse
import json
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from .mf68_aquifers import checked_file, HERE
else:
    from mf68_aquifers import checked_file, HERE

ROOT = "https://borealisdata.ca/api/access/datafile/"
PARTS = {
    "glreadme": ("71773", None, "769f35d8695da03467aad5351a6708ee63a8dbd81cece6766bfc3335dd3088d8"),
    "gldbfrange": ("71909", "0-94662266", "f4898ee58af13b5ecd510efcab6460e1fafc73f49f7550c929fc6446a1d2a7fe"),
    "glheaders": ("71909", "-65536", "d7f3942e754d53b37749a428d85c7f8e2468bad850d0641a6e4c23f6de16cb35"),
}


class SplitArchive:
    """Expose only the two downloaded byte ranges to Python's ZIP reader."""

    length = 2595563951

    def __init__(self, first, last):
        self.first = first
        self.last = last
        self.pos = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.length)[whence] + offset
        return self.pos

    def read(self, length=-1):
        end = self.length if length < 0 else min(self.pos+length, self.length)
        if end <= self.pos:
            return b""
        if end <= 94662267:
            stream, offset = self.first, self.pos
        elif self.pos >= self.length-65536:
            stream, offset = self.last, self.pos-(self.length-65536)
        else:
            raise ValueError("Requested unavailable geometry")
        stream.seek(offset)
        data = stream.read(end-self.pos)
        self.pos += len(data)
        return data


def selected_rows(source, identity):
    """Check the pinned release schema and identify regional polygon descendants."""
    header = source.read(769)
    count, width, size = struct.unpack_from("<IHH", header, 4)
    if (width, size) != (769, 1738) or header[-1] != 13:
        raise ValueError("Unexpected DBF header")
    fields = {}
    offset = 1
    for start in range(32, width-1, 32):
        name = header[start:start+11].split(b"\0")[0].decode("ascii")
        field_size = header[start+16]
        fields[name] = slice(offset, offset+field_size)
        offset += field_size
    if fields["IDENTITY_"] != slice(11,31) or offset != size:
        raise ValueError("Unexpected ID layout")
    found = []
    for start in range(0, count, 2048):
        block = source.read(min(count-start, 2048)*size)
        if len(block) != min(count-start, 2048)*size:
            raise ValueError("Short DBF record")
        ids = np.ndarray((len(block)//size,), dtype="S20", buffer=block, offset=11, strides=(size,))
        for index in np.flatnonzero(np.char.strip(ids) == identity.encode("ascii")):
            row = block[index*size:(index+1)*size]
            if row[0:1] == b" ":
                values = {k: row[fields[k]].strip().decode("ascii") for k in
                          ("OBJECTID_1", "IDENTITY_", "GUM_K", "logK_Ferr_", "K_stdev_x1", "MEAN", "DD")}
                found.append(dict(index0=int(start+index), **values))
    if source.read() not in (b"", b"\x1a"):
        raise ValueError("Trailing rows")
    return count, found


def run(work, dest, fetch=False):
    sources = {}
    for name, (number, byte_range, digest) in PARTS.items():
        url = ROOT+number
        checked_file(work/name, url, digest, fetch, byte_range)
        sources[name] = dict(url=url, byte_range=byte_range, sha256=digest)
    original = json.loads((HERE/"mf64/verification.json").read_bytes())["glhymps"]
    with (work/"gldbfrange").open("rb") as start, (work/"glheaders").open("rb") as end:
        with ZipFile(SplitArchive(start, end)) as archive, archive.open("GLHYMPS.dbf") as source:
            count, rows = selected_rows(source, original["polygon"])
            crc = archive.getinfo("GLHYMPS.dbf").CRC
    for row in rows:
        row["log10_permeability_m2"] = int(row["logK_Ferr_"])/100
        row["matches_old_log_after_rounding"] = round(original["log10_k_m2"]*100) == int(row["logK_Ferr_"])
        row["inherited"] = row["GUM_K"] == "1"
    report = dict(dataset="https://doi.org/10.5683/SP2/TTJNIU", sources=sources, records=count,
                  dbf_crc32=hex(crc), original_identity=original["polygon"], matches=rows,
                  geometry_checked=False, evidence="attribute_lineage_only")
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"glhymps2.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                     encoding="utf8", newline="\n")
    print(count, len(rows), [row["inherited"] for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fetch", action="store_true")
    run(**vars(parser.parse_args()))
