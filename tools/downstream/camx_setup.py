"""Prepare the official CAMx cases in an isolated Windows directory, without installers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from urllib.request import Request, urlopen

INDEX = Path(__file__).resolve().parents[2] / "docs/validation/downstream/camx"
CAMX = "https://www.camx.com/getmedia/"
MIRROR = "https://mirrors.kernel.org/sourceware/cygwin/"
CHUNK = 20 * 1024 * 1024


def verify(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Incorrect file size: {path}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha512" if len(checksum) == 128 else "sha256")
    if actual.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch: {path}")


def obtain(url, path, size, checksum):
    """Resume only complete ranges. Check content before any archive processing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        with partial.open("ab") as target:
            while target.tell() < size:
                lo = target.tell()
                hi = min(size, lo + CHUNK) - 1
                headers = {"Range": f"bytes={lo}-{hi}"} if size > CHUNK else {}
                with urlopen(Request(url, headers=headers), timeout=90) as f:
                    if headers and (f.status != 206 or f.headers["Content-Range"] != f"bytes {lo}-{hi}/{size}"):
                        raise ValueError(f"Wrong byte range for {url}")
                    data = f.read(hi - lo + 2)
                    if len(data) != hi - lo + 1:
                        raise ValueError(f"Incomplete download: {url}")
                    target.write(data)
        verify(partial, size, checksum)
        partial.rename(path)
    else:
        verify(path, size, checksum)


def files(root, cygwin):
    manifest = INDEX / ("cygwin.csv" if cygwin else "archives.csv")
    with manifest.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if cygwin:
                dest = root / "cyg-pkgs" / Path(row["path"]).name
                url, checksum = MIRROR + row["path"], row["sha512"]
            else:
                dest = root / row["path"]
                url, checksum = CAMX + row["source"], row["sha256"]
            if not dest.resolve().is_relative_to(root):
                raise ValueError("Cache path outside root")
            yield url, dest, int(row["bytes"]), checksum


def cygpath(root, name):
    """Map the Cygwin /usr/bin and /usr/lib mounts into a private prefix."""
    part = PurePosixPath(name)
    if part.parts[:2] in (("usr", "share"), ("usr", "src")):
        return None
    if part.is_absolute() or ".." in part.parts or ":" in name or "\\" in name:
        raise ValueError("Unsafe package member")
    if part.parts[:2] in (("usr", "bin"), ("usr", "lib")):
        part = part.relative_to("usr")
    target = (root / str(part)).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Unsafe package member")
    return target


def runtime(root):
    from backports import zstd

    prefix = root / "cyg"
    prefix.mkdir(exist_ok=False)
    for name in ("tmp", "home/model", "usr", "etc", "bin", "lib", "dev", "var/tmp"):
        (prefix / name).mkdir(parents=True, exist_ok=True)
    links = []
    for _, path, size, checksum in files(root, True):
        verify(path, size, checksum)
        stream = zstd.open(path, "rb") if path.suffix == ".zst" else path.open("rb")
        with stream, tarfile.open(fileobj=stream, mode="r|*") as archive:
            for member in archive:
                if not (member.isfile() or member.islnk()):
                    continue
                target = cygpath(prefix, member.name)
                if target is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if member.islnk():
                    links.append((cygpath(prefix, member.linkname), target))
                else:
                    with archive.extractfile(member) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
    for src, target in links:
        shutil.copyfile(src, target)


def unpack(root):
    for _, path, size, checksum in files(root, False):
        verify(path, size, checksum)
        reference = path.name == "740-stream.tgz"
        if reference:
            dst = root / "reference740"
        elif ".src." in path.name or path.name.startswith("v7.20."):
            dst = root if ".src." in path.name else root / "specific720"
        else:
            dst = root / "public740"
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = member.name
                # The "other" and version-specific archives both contain chemistry files.
                if "inputs_other-" in path.name and PurePosixPath(name).parts[0] not in ("icbc", "ptsrce"):
                    continue
                if reference:
                    if ".avrg.grd" not in name and not name.endswith(".out"):
                        continue
                    name = Path(name).name
                target = (dst / name).resolve()
                if not target.is_relative_to(dst):
                    raise ValueError("Unsafe archive member")
                target.parent.mkdir(exist_ok=True, parents=True)
                with archive.extractfile(member) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1024*1024)


def build(root, version):
    src = root / f"src.v{version}"
    shutil.copyfile(src / f"Includes/camx.prm.v{version}", src / "Includes/camx.prm")
    (src / "Modules").mkdir(exist_ok=True)
    fc = "gfortran -Wl,--stack,536870912"
    if version == "7.20":
        fc = fc.replace("gfortran ", "gfortran -fallow-argument-mismatch ")
    env = dict(os.environ, HOME="/home/model", TMPDIR="/tmp", TEMP=str(root), TMP=str(root),
               PATH=str(root / "cyg/bin") + os.pathsep + os.environ["PATH"], LANG="C", LC_ALL="C")
    cmd = ["make", "COMPILER=gfortran", "NCF=NCF4_NC", "NCF_INST=/usr", "FC=" + fc]
    with (root / f"build{version.replace('.', '')}.log").open("wb") as log:
        for args in [["modules"], ["-j4", "model"]]:
            subprocess.run([str(root / "cyg/bin/bash.exe"), "--noprofile", "--norc", "-c",
                            'export PATH=/usr/bin:/bin; exec "$@"', "bash", *cmd, *args],
                           cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    # GCC under Cygwin retains the final .gfortran extension from the Makefile.
    binary = src / f"CAMx.v{version}.noMPI.NCF4.gfortran"
    shutil.copyfile(binary, src / (binary.name + ".exe"))


def probe(root):
    """Link the same C and Fortran libraries, then read the original 3-D met file."""
    source = root / "probe_camx.f90"
    source.write_text("""program probe_camx
implicit none
include 'netcdf.inc'
integer :: fh, err, dimid, n, i, varid
character(5), parameter :: dims(4) = ['COL  ','ROW  ','LAY  ','TSTEP']
integer, parameter :: expected(4) = [158,91,20,25]
real :: temp
print *, nf_inq_libvers()
err=nf_open("public740/met/camx.3d.36km.20160610.nc",NF_NOWRITE,fh)
if (err.ne.0) error stop 1
do i=1,4
    err=nf_inq_dimid(fh,trim(dims(i)),dimid)
    if (err.ne.0) error stop 2
    err=nf_inq_dimlen(fh,dimid,n)
    if (err.ne.0.or.n.ne.expected(i)) error stop 3
    print *, dims(i),n
end do
err=nf_inq_varid(fh,'temperature',varid)
if (err.ne.0) error stop 4
err=nf_get_var1_real(fh,varid,[71,22,1,1],temp)
if (err.ne.0.or..not.(abs(temp).lt.1000.)) error stop 5
print *, "temperature(71,22,1,1)",temp
err=nf_close(fh)
if (err.ne.0) error stop 6
end
""", encoding="ascii")
    env = dict(os.environ, HOME="/home/model", TMPDIR="/tmp", TEMP=str(root), TMP=str(root),
               PATH=str(root / "cyg/bin") + os.pathsep + os.environ["PATH"])
    command = ("export PATH=/usr/bin:/bin; gfortran -o probe_camx probe_camx.f90"
               " -I/usr/include -L/usr/lib -lnetcdff -lnetcdf && ./probe_camx")
    with (root / "probe_camx.log").open("wb") as log:
        subprocess.run([str(root / "cyg/bin/bash.exe"), "--noprofile", "--norc", "-c", command],
                       cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "verify", "runtime", "unpack", "probe", "build720", "build740"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    work = args.root.resolve()
    if args.action in ("fetch", "verify"):
        for packages in (False, True):
            for url, path, size, checksum in files(work, packages):
                if args.action == "fetch":
                    obtain(url, path, size, checksum)
                else:
                    verify(path, size, checksum)
                print(path.name, size, flush=True)
    elif args.action == "runtime":
        runtime(work)
    elif args.action == "unpack":
        unpack(work)
    elif args.action == "probe":
        probe(work)
    else:
        build(work, "7.20" if args.action == "build720" else "7.40")
