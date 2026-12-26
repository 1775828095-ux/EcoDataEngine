"""Run W23 in the existing verified portable Windows WHPX environment.

Uses only a read-only guest base, a read-only input archive and private virtual
disks. The guest has no network, host filesystem sharing or physical disks.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

if __package__:
    from .wrf_cycle import DAY
else:
    from wrf_cycle import DAY

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[1] / "docs/validation/downstream/wrf/portable.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    expected = json.loads(MANIFEST.read_text(encoding="utf8"))
    tree = hashlib.sha256()
    for path in sorted(p for p in (root/"qemu").rglob("*") if p.is_file()):
        tree.update((path.relative_to(root).as_posix() + " " + digest(path) + "\n").encode("utf8"))
    if tree.hexdigest() != expected.pop("qemu-tree"):
        raise ValueError("different QEMU bundle")
    for key, value in expected.items():
        if digest(root/key) != value:
            raise ValueError("different portable dependency: " + key)
    print("Verified portable files", flush=True)
    return [root/k for k in expected if k.endswith(".udeb")]


def drivers(packages):
    """Read the data member of each pinned Debian installer package in memory."""
    for path in packages:
        raw = path.read_bytes()
        if raw[:8] != b"!<arch>\n":
            raise ValueError("bad Debian package")
        pos = 8
        while pos < len(raw):
            size = int(raw[pos+48:pos+58])
            if raw[pos:pos+16].startswith(b"data.tar"):
                content = raw[pos+60:pos+60+size]
                break
            pos += 60 + size + size%2
        else:
            raise ValueError("missing package data")
        with tarfile.open(fileobj=io.BytesIO(content), mode="r|*") as archive:
            for item in archive:
                if not item.isfile():
                    continue
                name = item.name.rsplit("/", 1)[-1]
                library = re.match(r".+?\.so\.\d+", name)
                if name == "mke2fs.conf":
                    yield "etc/mke2fs.conf", archive.extractfile(item).read()
                elif name == "mke2fs" or library:
                    yield "pilot/" + (library.group() if library else name), archive.extractfile(item).read()
                elif name in ("virtio_blk.ko.xz", "mbcache.ko.xz", "jbd2.ko.xz", "ext4.ko.xz"):
                    yield "pilot/" + name[:-3], lzma.decompress(archive.extractfile(item).read())


def overlay(entries):
    """Encode a small Linux initramfs overlay in newc format."""
    out = io.BytesIO()
    for index, (key, blob) in enumerate([("pilot", b""), *entries, ("TRAILER!!!", b"")], 1):
        name = key.encode() + b"\0"
        mode = 0o040755 if key == "pilot" else 0o100755
        header = (index, mode, 0, 0, 1, 0, len(blob), 0, 0, 0, 0, len(name), 0)
        out.write(b"070701" + "".join(f"{x:08x}" for x in header).encode() + name)
        out.write(b"\0" * (-out.tell() % 4))
        out.write(blob)
        out.write(b"\0" * (-out.tell() % 4))
    out.write(b"\0" * (-out.tell() % 512))
    return gzip.compress(out.getvalue(), mtime=0)


BOOT = b"""#!/bin/sh
export PATH=/sbin:/usr/sbin:/bin:/usr/bin
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
export LD_LIBRARY_PATH=/pilot
hostname wrf
echo '127.0.0.1 localhost wrf' > /etc/hosts
ip link set lo up
mkdir -p /dev/shm
mount -t tmpfs tmpfs /dev/shm
modprobe crc16
modprobe mbcache
for mod in virtio_blk mbcache jbd2 ext4; do
    if [ -e /pilot/$mod.ko ]; then insmod /pilot/$mod.ko; fi
done
sleep 1
cat /proc/partitions
sh /run-case.sh
echo "GUEST_EXIT=$?"
sync
poweroff -f
"""

# vda and vde are always fresh private virtual disks created by launch().
SETUP = """
set -eu
mkdir -p /case /base
/pilot/mke2fs -q -F -t ext4 /dev/vda
mount -t ext4 /dev/vda /case
mount -t ext4 -o ro,noload /dev/vdb /base
mkswap /dev/vde
swapon /dev/vde
cd /case
mkdir -p single fixed replacement platform
tar -xf /dev/vdc
export PATH=/base/pilot:$PATH
export LD_LIBRARY_PATH=/base/pilot:/pilot
for name in /base/*.TBL /base/RRTM* /base/CAMtr* /base/ETAMP*; do ln -s "$name" .; done
rc=0
"""

SINGLE = """
for name in /base/WPS_GEOG_LOW_RES /base/geogrid /base/metgrid /base/Vtable; do ln -s "$name" .; done
sh /solver.sh || rc=$?
df -k .
ls -l FILE* || true
mkdir output
for x in *.console *.log* exits.txt namelist.* wrfinput_d01 wrfbdy_d01 wrfout_d01* geo_em.d01.nc met_em.d01.*; do
    if [ -s "$x" ]; then ln -f "$x" output/"$x"; fi
done
cd output
tar -cf /dev/vdd *
"""

RETRO = """
sh /solver.sh || rc=$?
tar -cf /dev/vdd fixed replacement
"""

UPDATE = """
for arm in single fixed replacement; do
    cd /case/$arm
    for name in ../*.TBL ../RRTM* ../CAMtr* ../ETAMP*; do
        if [ -f "$name" ]; then ln -s "$name" .; fi
    done
    sh /solver.sh || rc=$?
    if [ "$rc" != 0 ]; then break; fi
done
cd /case
tar -cf /dev/vdd single fixed replacement
"""

REVIEW = UPDATE.replace("single fixed replacement", "single fixed platform")
TRIAL = UPDATE.replace("single fixed replacement", "trial")
STEPS = {"trial": ("wrf_skin.sh", TRIAL), "review": ("wrf_skin.sh", REVIEW), "single": ("wrf_d01.sh", SINGLE), "retro": ("wrf_retro.sh", RETRO),
         "update": ("wrf_skin.sh", UPDATE)}

FINISH = """
cd /
sync
umount /base
umount /case
exit "$rc"
"""


def seed(destination, source, mode):
    if mode in ("review", "update", "trial"):
        arms = {"review": ("single", "fixed", "platform"),
                "update": ("single", "fixed", "replacement"), "trial": ("trial",)}[mode]
        stamp = f"{DAY[:4]}-{DAY[4:6]}-{DAY[6:]}"
        names = {"geo_em.d01.nc", "namelist.input", "namelist.wps", "exits.txt"}
        names.update(f"met_em.d01.{stamp}_{hour}:00:00.nc" for hour in ("00", "03"))
        names.update(f"{exe}.{ext}" for exe in ("geogrid", "ungrib", "metgrid")
                     for ext in ("log", "console"))
        allowed = {f"{arm}/{name}" for name in names for arm in arms}
        with tarfile.open(source/"seed.tar", "r:") as src, tarfile.open(
                destination, "x", format=tarfile.GNU_FORMAT) as dest:
            for item in src:
                if not item.isfile() or item.name not in allowed or item.size > 10 * 1024**2:
                    raise ValueError("unexpected update archive member")
                allowed.remove(item.name)
                plain = tarfile.TarInfo(item.name)
                plain.size = item.size
                dest.addfile(plain, src.extractfile(item))
            if any(not key.endswith((".console", ".log")) for key in allowed):
                raise ValueError("missing WPS fields for update")
        return
    with tarfile.open(destination, "x", format=tarfile.GNU_FORMAT) as tar:
        if mode == "single":
            for hour, name in [(0, "GRIBFILE.AAA"), (3, "GRIBFILE.AAB")]:
                prefix = f"gfs.t00z.pgrb2.0p25.f{hour:03d}"
                info = json.loads((source/(prefix+".json")).read_text(encoding="utf8"))
                path = source/(prefix+".wps.grib2")
                if (f"/gfs.{DAY}/00/" not in info["url"] or info["lead_hours"] != hour
                        or len(info["records"]) != 171 or digest(path) != info["selected_sha256"]):
                    raise ValueError("wrong GFS cycle or checksum")
                tar.add(path, arcname=name, recursive=False)
        else:
            for arm in ("fixed", "replacement"):
                for name in ("namelist.input", "wrfinput_d01", "wrfbdy_d01"):
                    path = source/arm/name
                    if not path.is_file() or path.is_symlink():
                        raise ValueError("expected regular WRF inputs")
                    tar.add(path, arcname=arm+"/"+name, recursive=False)


def available_memory():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("usage", ctypes.c_ulong),
                    ("bytes", ctypes.c_ulonglong * 7)]

    state = Status()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise RuntimeError("memory check unavailable")
    physical, commit = (state.bytes[i] // 2**20 for i in (1, 3))
    print(f"Available physical {physical} MiB, commit {commit} MiB", flush=True)
    return min(physical, commit)


def ensure_memory(deadline=None):
    while available_memory() < 3072:
        wait = deadline - time.monotonic() if deadline is not None else 0
        if wait <= 0:
            raise RuntimeError("insufficient resources for the guest")
        time.sleep(min(wait, 5))


def disk(name, kind="raw", readonly=False):
    if "," in str(name):
        raise ValueError("unsupported comma in disk name")
    return ["-drive", f"if=virtio,file={name},format={kind}" + (",readonly=on" if readonly else "")]


def launch(root, mode, source, output, *, wait_resources=0):
    packages = verify(root)
    if mode == "check":
        return
    if os.name != "nt":
        raise RuntimeError("requires x86-64 Windows with WHPX")
    deadline = time.monotonic() + wait_resources
    ensure_memory(deadline)
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 6 * 1024**3:
        raise RuntimeError("less than 6 GiB free on output volume")
    data = output/"run.tar"
    log = output/"run.log"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        private = Path(tmp)
        seed(private/"inputs.tar", source, mode)
        filename, stage = STEPS[mode]
        script = HERE/filename
        shell = SETUP + f"export EDE_WRF_DAY={DAY}\n" + stage + FINISH
        entries = [*drivers(packages), ("wrf-init", BOOT), ("run-case.sh", shell.encode()),
                   ("solver.sh", script.read_text(encoding="utf8").encode())]
        with (private/"boot.gz").open("xb") as target, (root/"initrd.gz").open("rb") as original:
            shutil.copyfileobj(original, target)
            target.write(b"\0" * (-target.tell() % 4))
            target.write(overlay(entries))
        with data.open("xb") as target:
            target.truncate((96 if mode in ("review","update") else 80) * 1024**2)
        # During ungrib, PFILE and FILE pairs coexist before the PFILE cleanup.
        scratch = "4096M" if mode == "single" else "768M"
        for name, size in [("scratch.qcow2", scratch), ("swap.qcow2", "1024M")]:
            subprocess.run([root/"qemu/qemu-img.exe", "create", "-f", "qcow2", name, size],
                           check=True, cwd=private, creationflags=subprocess.CREATE_NO_WINDOW)
        args = [root/"qemu/qemu-system-x86_64.exe", "-L", root/"qemu/share", "-machine", "q35",
                "-accel", "whpx", "-cpu", "qemu64,-svm", "-smp", "2", "-m", "768",
                "-display", "none", "-monitor", "none", "-serial", "stdio", "-nic", "none",
                "-no-reboot", "-kernel", root/"linux", "-initrd", "boot.gz", "-append",
                "console=ttyS0 rdinit=/wrf-init panic=1 nokaslr quiet",
                *disk("scratch.qcow2", "qcow2"), *disk(root/"work.qcow2", "qcow2", True),
                *disk("inputs.tar", readonly=True), *disk(data), *disk("swap.qcow2", "qcow2")]
        ensure_memory(deadline)
        with log.open("x", encoding="utf8") as out:
            print("EDE_WRF_DAY", DAY, "mode", mode, "script SHA256", digest(script), file=out, flush=True)
            subprocess.run(args, cwd=private, check=True, timeout=850, stdin=subprocess.DEVNULL,
                           stdout=out, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        if "GUEST_EXIT=0" not in log.read_text(errors="replace").splitlines():
            raise RuntimeError("guest incomplete, see run.log")
    print("Guest completed. Verify run.tar with the baseline or retrospective scoring script.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", *STEPS])
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--wait-resources", type=int, default=0,
                        help="wait up to this many seconds for existing memory checks (default 0)")
    options = parser.parse_args()
    if options.wait_resources < 0:
        parser.error("resource wait must be nonnegative")
    if options.mode != "check" and (options.source is None or options.output is None):
        parser.error("runs need source and fresh output paths")
    launch(options.root.resolve(strict=True), options.mode,
           options.source.resolve(strict=True) if options.source else None,
           options.output.resolve() if options.output else None, wait_resources=options.wait_resources)
