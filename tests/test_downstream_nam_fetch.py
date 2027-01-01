"""Two raw LZMA2 streams in one tiny archive, with no network traffic."""
import hashlib
from io import BytesIO
import lzma
from pathlib import Path
from zlib import crc32

import pytest

from tools.downstream import nam_fetch as nam


@pytest.fixture()
def sample(monkeypatch, tmp_path):
    block = 64
    rows = [bytes(range(256)) * 2, b"second" * 130, b"third" * 95]
    skipped = b"skip" * 70

    def encode(data, prefix=b""):
        stream = prefix + lzma.compress(data, format=lzma.FORMAT_RAW,
                                        filters=[dict(id=lzma.FILTER_LZMA2, dict_size=2**24)])
        stream += b"\0" * (-len(stream) % block)
        return [stream[i:i + block] for i in range(0, len(stream), block)]

    first = encode(skipped + b"".join(rows), b"H" * 32)
    pieces = encode(b"".join(rows))
    payload = b"".join(first + pieces)
    archive = tmp_path / "full.7z"
    archive.write_bytes(payload)
    monkeypatch.setattr(nam, "MD5", hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(nam, "ARCHIVE_SIZE", len(payload))
    monkeypatch.setattr(nam, "OFFSET", len(first) * block)
    monkeypatch.setattr(nam, "BLOCK", block)
    monkeypatch.setattr(nam, "PARTS", [hashlib.sha256(b).hexdigest() for b in pieces])
    monkeypatch.setattr(nam, "MEMBERS", [
        (site, len(data), crc32(data), hashlib.sha256(data).hexdigest())
        for site, data in zip(nam.PILOT, rows)])
    monkeypatch.setattr(nam, "MN_PARTS", [hashlib.sha256(b).hexdigest() for b in first])
    monkeypatch.setattr(nam, "MN_MEMBERS", [
        ("07010101", len(skipped), crc32(skipped), None),
        *((site, len(data), crc32(data), hashlib.sha256(data).hexdigest())
          for site, data in zip(nam.MN_PILOT, rows))])
    return archive, pieces, rows


def test_nam_extract_requested_member_only_and_check_archive(tmp_path, sample):
    archive, _, rows = sample
    nam.recover(tmp_path, [nam.PILOT[1]], archive, offline=True)
    [out] = (tmp_path / "basins").iterdir()
    assert out.read_bytes() == rows[1]
    archive.write_bytes(b"x" + archive.read_bytes()[1:])
    with pytest.raises(ValueError, match="archive"):
        nam.recover(tmp_path, [nam.PILOT[1]], archive, offline=True)


@pytest.mark.parametrize("region,stream", [("mo", 1), ("mn", 0)])
def test_nam_resume_and_check_partial_response(tmp_path, sample, monkeypatch, region, stream):
    archive, pieces, rows = sample
    parts = tmp_path / "parts"
    parts.mkdir()
    pilot = nam.PILOT if region == "mo" else nam.MN_PILOT
    cached = parts / f"{stream}-000.bin"
    cached.write_bytes(pieces[0] if region == "mo" else archive.read_bytes()[:nam.BLOCK])
    requested = []

    def response(request, timeout):
        interval = request.get_header("Range").removeprefix("bytes=")
        a, b = map(int, interval.split("-"))
        requested.append(a)
        reply = BytesIO(archive.read_bytes()[a:b + 1])
        reply.status = 206
        reply.headers = {"Content-Range": f"bytes {interval}/{nam.ARCHIVE_SIZE}"}
        return reply

    monkeypatch.setattr(nam, "urlopen", response)
    nam.recover(tmp_path, pilot[:2], region=region)
    assert requested[0] == (nam.OFFSET if region == "mo" else 0) + nam.BLOCK
    assert (tmp_path / "basins" / (pilot[0] + ".zip")).read_bytes() == rows[0]
    count = len(requested)
    nam.recover(tmp_path, pilot[:2], offline=True, region=region)
    assert len(requested) == count
    cached.write_bytes(b"x" * nam.BLOCK)
    with pytest.raises(ValueError, match="damaged"):
        nam.recover(tmp_path, pilot[:2], offline=True, region=region)

    def ignored(request, timeout):
        reply = response(request, timeout)
        reply.status = 200
        return reply

    monkeypatch.setattr(nam, "urlopen", ignored)
    with pytest.raises(ValueError, match="range"):
        nam.recover(tmp_path, pilot[:2], region=region)


@pytest.mark.parametrize("idx,value", [(2, 0), (3, "invalid hash")])
def test_nam_reject_bad_member_digest(tmp_path, sample, idx, value):
    archive, _, _ = sample
    changed = list(nam.MEMBERS[0])
    changed[idx] = value
    nam.MEMBERS[0] = tuple(changed)
    with pytest.raises(ValueError, match="mismatch"):
        nam.recover(tmp_path, [nam.PILOT[0]], archive)
    assert not list((tmp_path / "basins").iterdir())


def test_nam_cli_default_and_mn_do_not_overwrite(tmp_path, sample, capsys):
    archive, _, rows = sample
    args = ["--work", str(tmp_path), "--archive", str(archive), "--offline"]
    nam.main(args)
    assert capsys.readouterr().out.splitlines() == [
        f"{site} {len(data)} {hashlib.sha256(data).hexdigest()}"
        for site, data in zip(nam.PILOT, rows)]
    nam.main(args + ["--region", "mn"])
    assert {p.stem for p in (tmp_path / "basins").iterdir()} == set(nam.PILOT + nam.MN_PILOT)
    target = tmp_path / "basins" / (nam.MN_PILOT[-1] + ".zip")
    assert target.read_bytes() == rows[-1]
    target.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        nam.main(args + ["--region", "mn", "--huc", nam.MN_PILOT[-1]])
    assert target.read_bytes() == b"previous"


def test_nam_mn_checks_skipped_member_and_rejects_other_hucs(tmp_path, sample):
    archive, _, _ = sample
    for site in ("07010101", nam.PILOT[0]):
        with pytest.raises(ValueError, match="pilot"):
            nam.recover(tmp_path, [site], archive, region="mn")
    nam.MN_MEMBERS[0] = ("07010101", nam.MN_MEMBERS[0][1], 0, None)
    with pytest.raises(ValueError, match="CRC mismatch for 07010101"):
        nam.recover(tmp_path, [nam.MN_PILOT[0]], archive, region="mn")
    assert not list((tmp_path / "basins").iterdir())


def test_nam_verify_only_forbids_writes_and_network(tmp_path, sample, monkeypatch):
    archive, _, rows = sample
    basins = tmp_path / "basins"
    basins.mkdir()
    (basins / (nam.MN_PILOT[0] + ".zip")).write_bytes(rows[0])
    original_open = Path.open

    def read_only(path, mode="r", *args, **kwargs):
        assert mode == "rb"
        return original_open(path, mode, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Verification must not write or download")

    monkeypatch.setattr(Path, "open", read_only)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(nam, "urlopen", forbidden)
    args = ["--work", str(tmp_path), "--region", "mn", "--verify-only"]
    with pytest.raises(ValueError, match="cached block"):
        nam.main(args)
    args += ["--archive", str(archive)]
    nam.main(args + ["--huc", nam.MN_PILOT[0]])
    with pytest.raises(FileNotFoundError):
        nam.main(args + ["--huc", nam.MN_PILOT[1]])
