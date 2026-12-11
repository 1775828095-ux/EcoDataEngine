"""Restore the project's pinned official Galileo Nano files, including their licence."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "0f0b5b95ac81acef4b74cf4686dc877202f4541b"
FILES = {
    "LICENSE": "be77d9965ce4fce0f874c34967c44a2a4d919035ec2299a35af15f996d5e46a6",
    "single_file_galileo.py": "a94a2c1ee6ce541a2b09dcdaab6b5b3bd4edbee6b0108aa8a01bfe7a6395888d",
    "config/normalization.json": "baea3828a8750e0b570cb2fad5cd30bb249f1f001988d842cc4246860e799ff3",
    "data/models/nano/config.json": "8ec17cb83cb78d987b4b920b9c1c35aa245ec0f80e1abf0c22d6f77d828f431c",
    "data/models/nano/encoder.pt": "eab6acacf527886a508a555bc24efe4b4a2cf91b162e84cd1c4a1807e942180c",
}


def restore(root):
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as scratch:
        staged = []
        for name, expected in FILES.items():
            target = root / name
            if target.exists():
                if sha256(target.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Existing Galileo file differs from pinned revision: {name}")
                continue
            url = f"https://raw.githubusercontent.com/nasaharvest/galileo/{REVISION}/{name}"
            with urlopen(url, timeout=45) as response:
                data = response.read(8 * 1024 * 1024)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Galileo checksum mismatch: {name}")
            partial = Path(scratch) / name
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_bytes(data)
            staged.append((partial, target))
        for partial, target in staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial.replace(target)


if __name__ == "__main__":
    restore(Path(__file__).resolve().parents[1] / "external" / "galileo")
    print(f"Verified official Galileo Nano runtime at revision {REVISION}.")
