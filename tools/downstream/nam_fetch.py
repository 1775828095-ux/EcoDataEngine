"""Recover three NAM pilot projects from Zenodo 12750127 without unpacking 132.

The publisher gives the size and MD5 of the complete 7z. The byte offsets,
member sizes and CRCs below are from its solid-stream directory. SHA256 pins
our frozen partial download and reassembled inputs. It does not imply that
the full archive was downloaded. No code from the archive is executed here.
"""
import argparse
from hashlib import file_digest, sha256
import lzma
from pathlib import Path
from urllib.request import Request, urlopen
from zlib import crc32

URL = "https://zenodo.org/api/records/12750127/files/NAM_UMRB_SWAT+.7z/content"
ARCHIVE_SIZE = 5_748_310_558
MD5 = "2aee3bfd7d8abb45175bbcf24a9a3a4b"
OFFSET = 32 + 4_094_936_618  # second solid stream, starts with member 93
BLOCK = 8 * 1024**2
MEMBERS = [
    # HUC8, decoded bytes, CRC32, SHA256 for requested outputs
    ("07110003", 25141354, 3738376098, None),
    ("07110004", 52733616, 4050203284, None),
    ("07110005", 21324872, 2397413059, "cb0a93e700e84e59c8dbc1e3640da267d3b790a76abca2f656c1b4ebbfc75e00"),
    ("07110006", 29137085, 4080967500, "05aa22dff59653a7756d8ae954b434f25b2816226c262f3fdeadfbdbff24e908"),
    ("07110007", 20452936, 1727269649, None),
    ("07110008", 31754287, 3422851853, "ea3d2be7c061c740983b7b11024e7b9dcad4f162199d4f88173c661614b606a6"),
]
PILOT = [name for name, _, _, digest in MEMBERS if digest]
PARTS = [
    "c72985ef4af4ae125c7bddca417de24c1ae230cab6177532b81bde9dcadd7de1",
    "a05697429a96837333e3ca1034b55b07eb871032b671d934af8feab2c75a39ea",
    "5b88e3a50ac07dcfddda1a40d997cae9c5873df8913648f3980406c2f397dfcd",
    "e21617b11667a61d84961eec9c4bca726a8e3f542d883e8be58bc5d9c4c3ef8a",
    "10dfaca2a492007d181049645ca51442a77e287c1e635018a1e7de4b5d4d1bc5",
    "fc61e769ecc6b5da8b098dfaf14215e2e7f476032d5723ff8980bdc2413872e3",
    "077e619623d9daacf5567e0a94e3b9b4f63bc21afaf9f3e21c5d69edcfd6d823",
    "17ac7bbc1392e0447090f0aebfb14d984a3877a3dd313936b41c2c24dedcc817",
    "2d572e39565babaff9b3b86db1bcef3f89a16bce70ccb741cb807b7114bf60c7",
    "168f8fcd61a7cba43fad686b5bafed5e4724ea98a4954ee5adc37965bf5c2364",
    "a139c126c7a53d664664a67f8f5b971a2d5fdc35a77baa342697540d9d98b2e2",
    "f9d4701421cd4be33a6ebf0d8a62b8f30ab2ece0ed54758db3f33bb972860fe8",
    "2d9b16cc068b92bcdccc3051f7e44a4031c18dc6ae90eb2ac0811fccb9a2b5da",
    "b770f354e686c133a809e5fbb637ed3498850838af94e584ef156b45fdb2f9b9",
    "f447112b05b24cf72658b8d9a55ab1155d7a6539db59a368af966a9e47b5ab45",
    "926c2cb19b97e7495afb2926a7868d6b6d39393181bf82d18b233261dd2741ac",
    "ddefa6920eae4edb67a61a54952f6e82db51ab1149e45598430f71b1920c9459",
    "030118bb44b3602cd17f15abdc009236cd49262e4c2cee6f0bbc27126d3b3bb9",
    "bcc54c66d5112bc767e4ddf4f71942c3a73faa682fba877505a56cdb22971c67",
    "db67100969518d7f197e90bfd48fcd76a8761769ac56a83949f2ecce950dab28",
    "c474417e67975033427fa41a1084d69ca9aa363c57eaefd126296fd5b35f78c4",
]


def blocks(work, archive, offline):
    if archive is not None:
        with archive.open("rb") as src:
            if archive.stat().st_size != ARCHIVE_SIZE or file_digest(src, "md5").hexdigest() != MD5:
                raise ValueError("Complete archive differs from Zenodo record 12750127")
            src.seek(OFFSET)
            for _ in PARTS:
                yield src.read(BLOCK)
        return
    parts = work / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, digest in enumerate(PARTS):
        file = parts / f"1-{i:03}.bin"
        if file.is_file() and file.stat().st_size == BLOCK:
            data = file.read_bytes()
            if sha256(data).hexdigest() == digest:
                yield data
                continue
        if offline:
            raise ValueError(f"Missing or damaged cached block {i}")
        start = OFFSET + i * BLOCK
        span = f"{start}-{start + BLOCK - 1}"
        request = Request(URL, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=160) as response:
            if (response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_SIZE}"):
                raise ValueError("Server did not return the requested byte range")
            data = response.read(BLOCK + 1)
        if len(data) != BLOCK or sha256(data).hexdigest() != digest:
            raise ValueError(f"Invalid downloaded block {i}")
        file.write_bytes(data)
        yield data


def recover(work, sites, archive=None, offline=False):
    todo = set(sites)
    if not todo or todo.difference(PILOT):
        raise ValueError("Choose one or more of the three pilot HUC8s")
    basins = work / "basins"
    basins.mkdir(parents=True, exist_ok=True)
    decoder = lzma.LZMADecompressor(
        format=lzma.FORMAT_RAW, filters=[dict(id=lzma.FILTER_LZMA2, dict_size=2**24)])
    incoming = iter(blocks(work, archive, offline))
    buf = bytearray()
    for name, size, crc, digest in MEMBERS:
        while len(buf) < size:
            data = next(incoming, None)
            if not data:
                raise ValueError("Incomplete NAM stream")
            buf.extend(decoder.decompress(data))
        current = buf[:size]
        del buf[:size]
        if crc32(current) != crc:
            raise ValueError(f"CRC mismatch for {name}")
        if name in todo:
            if sha256(current).hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch for {name}")
            target = basins / f"{name}.zip"
            if target.exists():
                if target.read_bytes() != current:
                    raise FileExistsError(f"Different archive already at {target}")
            else:
                target.write_bytes(current)
            print(name, size, digest, flush=True)
            todo.remove(name)
            if not todo:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Use the complete original .7z instead of ranges")
    parser.add_argument("--offline", action="store_true", help="Require cached parts or local archive")
    parser.add_argument("--huc", nargs="+", choices=PILOT, default=PILOT)
    args = parser.parse_args()
    recover(args.work, args.huc, args.archive, args.offline)
