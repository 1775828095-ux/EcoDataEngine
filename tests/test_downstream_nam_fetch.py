"""Tiny in-memory LZMA2 fixtures exercise both paths without network traffic."""
import hashlib
from io import BytesIO
import lzma
from zlib import crc32

import pytest

from tools.downstream import nam_fetch as nam


@pytest.fixture()
def sample(monkeypatch, tmp_path):
    rows = [b"first" * 50, b"second" * 130]
    encoded = lzma.compress(b"".join(rows), format=lzma.FORMAT_RAW,
                            filters=[dict(id=lzma.FILTER_LZMA2, dict_size=2**24)])
    block = 8
    encoded += b"\0" * (-len(encoded) % block)
    pieces = [encoded[i:i + block] for i in range(0, len(encoded), block)]
    payload = b"prefix" + encoded
    archive = tmp_path / "full.7z"
    archive.write_bytes(payload)
    monkeypatch.setattr(nam, "MD5", hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(nam, "ARCHIVE_SIZE", len(payload))
    monkeypatch.setattr(nam, "OFFSET", 6)
    monkeypatch.setattr(nam, "BLOCK", block)
    monkeypatch.setattr(nam, "PARTS", [hashlib.sha256(b).hexdigest() for b in pieces])
    monkeypatch.setattr(nam, "MEMBERS", [
        (site, len(data), crc32(data), hashlib.sha256(data).hexdigest())
        for site, data in zip(nam.PILOT, rows)])
    return archive, pieces, rows


def test_nam_extract_requested_member_only_and_check_archive(tmp_path, sample):
    archive, _, rows = sample
    nam.recover(tmp_path, [nam.PILOT[1]], archive, offline=True)
    [out] = (tmp_path / "basins").iterdir()
    assert out.read_bytes() == rows[1]
    archive.write_bytes(b"x" + archive.read_bytes()[1:])
    with pytest.raises(ValueError, match="archive"):
        nam.recover(tmp_path, [nam.PILOT[1]], archive, offline=True)


def test_nam_resume_and_check_partial_response(tmp_path, sample, monkeypatch):
    archive, pieces, rows = sample
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "1-000.bin").write_bytes(pieces[0])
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
    nam.recover(tmp_path, nam.PILOT[:2])
    assert requested[0] == nam.OFFSET + nam.BLOCK
    assert (tmp_path / "basins" / (nam.PILOT[0] + ".zip")).read_bytes() == rows[0]
    nam.recover(tmp_path, nam.PILOT[:2], offline=True)
    (parts / "1-000.bin").write_bytes(b"x" * nam.BLOCK)
    with pytest.raises(ValueError, match="damaged"):
        nam.recover(tmp_path, nam.PILOT[:2], offline=True)

    def ignored(request, timeout):
        reply = response(request, timeout)
        reply.status = 200
        return reply

    monkeypatch.setattr(nam, "urlopen", ignored)
    with pytest.raises(ValueError, match="range"):
        nam.recover(tmp_path, nam.PILOT[:2])


@pytest.mark.parametrize("idx,value", [(2, 0), (3, "invalid hash")])
def test_nam_reject_bad_member_digest(tmp_path, sample, idx, value):
    archive, _, _ = sample
    changed = list(nam.MEMBERS[0])
    changed[idx] = value
    nam.MEMBERS[0] = tuple(changed)
    with pytest.raises(ValueError, match="mismatch"):
        nam.recover(tmp_path, [nam.PILOT[0]], archive)
    assert not list((tmp_path / "basins").iterdir())
