"""Restore the optional gridding and emission workers in a Windows CPython 3.12 environment."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / ".venv-capability-v5"
PLATFORM = ROOT / ".venv/Scripts/python.exe"
REQUIREMENTS = ROOT / "requirements-v5-grid-win-py312.txt"

PROBE = """
import importlib.metadata as md
import json
from pyresample import kd_tree
from pyresample.bilinear import NumpyBilinearResampler
from emiproc.regrid import calculate_weights_mapping, weights_remap
from emiproc.profiles.temporal.operators import create_scaling_factors_time_serie
from emiproc.profiles.temporal.profiles import DailyProfile
import h5py, h5netcdf
print(json.dumps({p: md.version(p) for p in ('emiproc', 'pyresample', 'h5py', 'h5netcdf')}))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Also execute desktop trials and reread the exported NetCDF products")
    parser.add_argument("--check-only", action="store_true", help="Check the existing worker without installing packages")
    args = parser.parse_args()
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        parser.error("Run with the Windows 64-bit CPython 3.12 interpreter")
    if args.verify and not PLATFORM.is_file():
        parser.error("Prepare the project .venv with the desktop dependencies and pytest before running --verify")
    scratch = ROOT / ".desktop-tmp"
    scratch.mkdir(exist_ok=True)
    python = WORKER / "Scripts/python.exe"
    with TemporaryDirectory(dir=scratch, prefix="v5-install-") as temp:
        env = dict(os.environ, TEMP=temp, TMP=temp, TMPDIR=temp, PIP_CACHE_DIR=str(scratch / "pip-v5"),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        for key in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
            env.pop(key, None)
        def run(command, **kwargs):
            return subprocess.run(command, cwd=ROOT, env=env, check=True, **kwargs)
        if not python.is_file():
            if args.check_only:
                parser.error("No isolated V5 worker is installed in this checkout")
            if WORKER.exists() and any(WORKER.iterdir()):
                parser.error(f"Existing incomplete worker directory: {WORKER}")
            run([sys.executable, "-m", "venv", str(WORKER)])
        identity = json.loads(run([str(python), "-c", "import json,struct,sys; print(json.dumps(["
                                   "sys.version_info[:2],struct.calcsize('P'),sys.prefix]))"],
                                  capture_output=True, text=True).stdout)
        if identity[:2] != [[3,12], 8] or Path(identity[2]).resolve() != WORKER.resolve():
            parser.error("The existing V5 worker does not match the required Python or directory")
        pip = [str(python), "-m", "pip", "--disable-pip-version-check", "--require-virtualenv"]
        if not args.check_only:
            run([*pip, "install", "--only-binary=:all:", "--index-url", "https://pypi.org/simple", "-r", str(REQUIREMENTS)])
        run([*pip, "check"])
        expected = dict(line.strip().split("==") for line in REQUIREMENTS.read_text().splitlines()
                        if line.strip() and not line.startswith("#"))
        installed = json.loads(run([str(python), "-c", "import importlib.metadata as m,json,sys; "
                                    "print(json.dumps({p:m.version(p) for p in sys.argv[1:]}))", *expected],
                                   text=True, capture_output=True).stdout)
        if installed != expected:
            parser.error("Installed package versions differ from the verified V5 lock")
        run([str(python), "-c", PROBE])
        if args.verify:
            run([str(PLATFORM), "-m", "pytest", "-q", str(ROOT / "tests/test_field_workflow_v5_runtime.py"),
                 "--basetemp", str(Path(temp) / "pytest")])


if __name__ == "__main__":
    main()
