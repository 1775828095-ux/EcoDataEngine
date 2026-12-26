"""Select private restart storage for large, source-installed desktop jobs."""
import os
from pathlib import Path
import shutil
import sys

MIN_BYTES = 1 << 30


def checkpoint_root(field, frames, output):
    # Never get a cache location from an imported task, receipt or archive.
    profile = os.environ.get("LOCALAPPDATA")
    size = int(field.size) * int(field.dtype.itemsize)
    if (type(frames) is not int or frames < 1 or size < MIN_BYTES or field.shape[0] <= frames or not profile
            or not Path(profile).is_absolute() or getattr(sys, "frozen", False)
            or not (Path(__file__).resolve().parents[1] / "algorithms/streaming_deployment.py").is_file()):
        return None
    cache = Path(profile) / "EcoDataEngine" / "verified-slabs"
    try:
        # Budget for cache + simultaneous staged output even on one volume.
        if shutil.disk_usage(profile).free < 2 * size + (256 << 20):
            return None
        if shutil.disk_usage(Path(output).parent).free < size + (256 << 20):
            return None
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not os.access(cache, os.W_OK):
            return None
    except OSError:
        return None
    return cache
