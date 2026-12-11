"""Install the two verified official ForDs kernels and their upstream MIT license."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecodata.algorithms.fords import COMMIT, SOURCE_HASHES, UPSTREAM, source_verified

REPOSITORY = "leelew/ForDs"
MAX_BYTES = 256 * 1024


def download(path):
    urls = [
        (f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}", False),
        (f"https://api.github.com/repos/{REPOSITORY}/contents/{path}?ref={COMMIT}", True),
    ]
    errors = []
    for url, encoded in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "EcoDataEngine-ForDs-setup"})
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read(MAX_BYTES + 1)
            if len(payload) > MAX_BYTES:
                raise ValueError("download exceeded size limit")
            if encoded:
                document = json.loads(payload)
                if document["encoding"] != "base64":
                    raise ValueError("unexpected GitHub response encoding")
                payload = base64.b64decode("".join(document["content"].splitlines()), validate=True)
            if hashlib.sha256(payload).hexdigest() != SOURCE_HASHES[path]:
                raise ValueError("official content differs from pinned SHA-256")
            return payload
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Unable to verify " + path + ": " + " | ".join(errors))


def install(target=UPSTREAM):
    target = Path(target)
    if source_verified(target):
        return
    manifest = target / "source_evidence.json"
    record = {"commit": COMMIT, "repository": f"https://github.com/{REPOSITORY}", "files": []}
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record.get("commit") != COMMIT or not isinstance(record.get("files"), list):
            raise ValueError("existing ForDs manifest is for an unknown version; files preserved")
    entries = {entry["path"]: entry for entry in record["files"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fords-stage-", dir=target.parent) as temp:
        stage = Path(temp)
        missing = []
        for path, digest in SOURCE_HASHES.items():
            local = target / path
            if path in entries and entries[path].get("sha256") != digest:
                raise ValueError(f"existing manifest has conflicting hash for {path}; files preserved")
            if local.exists():
                if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"existing {path} differs from the pinned upstream file; files preserved")
            else:
                pending = stage / path
                pending.parent.mkdir(parents=True, exist_ok=True)
                pending.write_bytes(download(path))
                missing.append(path)
            entries.setdefault(path, {"path": path, "sha256": digest})
        record["files"] = list(entries.values())
        (stage / manifest.name).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        target.mkdir(parents=True, exist_ok=True)
        for path in missing:
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            (stage / path).replace(destination)
        (stage / manifest.name).replace(manifest)
    if not source_verified(target):
        raise RuntimeError("post-install source and license verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check installed files without network access")
    options = parser.parse_args()
    if not options.check_only:
        install()
    if not source_verified():
        raise SystemExit("ForDs pinned implementation and MIT license unavailable or modified.")
    print(f"ForDs {COMMIT}: verified two source files and MIT license at {UPSTREAM}")


if __name__ == "__main__":
    main()
